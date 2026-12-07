"""Direct donor-cluster inference for occupancy minus conditional molecular H²."""

import numpy as np
from scipy.special import rel_entr
from scipy.stats import norm, t
from threadpoolctl import threadpool_limits


METRICS = ('occupancy', 'molecular', 'total', 'occupancy_minus_molecular')


def _mass_upper(value, cluster_bound, log_tests):
    """One-sided Chernoff region for a sum of independent bounded donor terms.

    Cluster widths b_i sum to one. Convexity of exp and concavity of log give
    E exp(t sum X_i/b_max) <= (1-p+p exp(t))**(1/b_max), p=E sum X_i.
    """
    lo, hi = min(value, 1.), 1.
    for _ in range(48):
        mid = (lo + hi) / 2
        if rel_entr(value, mid) + rel_entr(1-value, 1-mid) <= cluster_bound * log_tests:
            lo = mid
        else:
            hi = mid
    return hi


def _support(x, y, min_eff):
    # Means in these two arms enter equally, even with different donor counts.
    sx, sy = x / len(x), y / len(y)
    total = sx.sum(axis=0) + sy.sum(axis=0)
    return total**2 >= min_eff * (np.square(sx).sum(axis=0) + np.square(sy).sum(axis=0)) + 1e-30


def _features(arms, missing, structural, z, weight):
    """Estimate signed Hellinger coordinates and their joint donor perturbations."""
    n = [len(x) for x in arms]
    p_rows = [x.sum(axis=2) if missing is None else x.sum(axis=2) + m for x, m in
              zip(arms, [None]*4 if missing is None else missing)]
    p = np.stack([x.mean(axis=0) for x in p_rows])
    j = np.stack([x.mean(axis=0) for x in arms])
    f = np.divide(j, p[:, :, None], out=np.zeros_like(j), where=p[:, :, None] > 0)
    a, b = (p[1] + p[2]) / 2, (p[3] + p[0]) / 2
    fa, fb = (f[1] + f[2]) / 2, (f[3] + f[0]) / 2
    threshold = max(4, int(np.ceil(min(n)**.25)))
    # Exclude poorly replicated masses/bins from the Gaussian approximation.
    # Their combined contribution is bounded directly on the captured-mass scale.
    occ = _support(p_rows[1], p_rows[2], threshold) & _support(p_rows[3], p_rows[0], threshold)
    mol = occ & np.all(np.stack([(row > 0).sum(axis=0) >= threshold for row in p_rows]), axis=0)
    if arms[0].shape[2] > 1:
        mol &= (_support(arms[1], arms[2], threshold) & _support(arms[3], arms[0], threshold)).all(axis=1)
    if min(n) < 8:
        occ[:], mol[:] = False, False
    active = ~structural.all(axis=0)
    either_endpoint_absent = (structural[1] & structural[2]) | (structural[0] & structural[3])
    molecular_possible = active & ~either_endpoint_absent & (arms[0].shape[2] > 1)
    mol &= molecular_possible
    fixed_o = active & either_endpoint_absent
    fixed_m = molecular_possible & structural.any(axis=0)
    omitted_o, omitted_m = active & ~occ, molecular_possible & ~mol
    scale = np.sqrt(weight / 2.)
    u = scale * (np.sqrt(a[occ]) - np.sqrt(b[occ]))
    geom = (a[mol] * b[mol])**.25
    v = scale * geom[:, None] * (np.sqrt(fa[mol]) - np.sqrt(fb[mol]))
    draws = len(z[0])
    eu, ev = np.zeros((draws, len(u))), np.zeros((draws, *v.shape))
    # The worst-case change caused by unmeasured molecular mass uses an upper
    # bound on sqrt(ab)/p_g at each regular state (see _project below).
    ratios = missing is not None and mol.any()
    er = np.zeros((draws, 4, mol.sum())) if ratios else None
    for h, (x, row, multiplier) in enumerate(zip(arms, p_rows, z)):
        sign = 1 if h in (1, 2) else -1
        mass, law = (a, fa) if sign == 1 else (b, fb)
        # One multiplier per independent donor. Its copies in other arms,
        # strata and maps coincide. Centering the complete row preserves the simplex.
        multiplier = multiplier / np.sqrt(n[h] * (n[h] - 1))
        dp = multiplier @ (row - p[h])
        eu += scale * sign * .25 * dp[:, occ] / np.sqrt(mass[occ])
        if mol.any():
            df = (x[:, mol] - row[:, mol, None] * f[h, mol]) / p[h, mol, None]
            df = (multiplier @ df.reshape(n[h], -1)).reshape(draws, *v.shape)
            ev += .125 * v * (dp[:, mol] / mass[mol])[:, :, None]
            ev += scale * sign * .25 * geom[:, None] * df / np.sqrt(law[mol])
        if ratios:
            er += (.25 * dp[:, mol] / mass[mol])[:, None, :]
            er[:, h] -= dp[:, mol] / p[h, mol]
    def omitted(mask):
        return weight * np.mean(p[:, mask].sum(axis=1))
    return {'occupancy': np.square(u).sum(), 'molecular': np.square(v).sum(),
            'u2': np.square(eu).sum(axis=1), 'v2': np.square(ev).sum(axis=(1, 2)),
            'ratio_error': np.max(abs(er), axis=(1, 2)) if ratios else np.zeros(draws),
            'ratio': np.max(np.square(geom) / p[:, mol]) if ratios else 0.,
            'omitted_occupancy': omitted(omitted_o), 'omitted_molecular': omitted(omitted_m),
            'omitted_total': omitted(omitted_o | omitted_m),
            'fixed_tail': {'occupancy': np.array_equal(omitted_o, fixed_o),
                           'molecular': np.array_equal(omitted_m, fixed_m),
                           'total': np.array_equal(omitted_o | omitted_m, fixed_o | fixed_m)},
            'missing_fraction': 0. if missing is None else weight * np.mean([m.sum(axis=1).mean() for m in missing]),
            'occupancy_tail': bool(np.any(active & ~occ)), 'molecular_tail': bool(np.any(molecular_possible & ~mol)),
            'occupancy_states': np.flatnonzero(occ).tolist(), 'molecular_states': np.flatnonzero(mol).tolist(),
            'active_states': int(active.sum()), 'effective_donor_threshold': threshold}


def _bounded_draws(arms, missing, structural, multipliers, weight):
    # Limit temporary draw × state × molecular outcome matrices for larger
    # prespecified panels. Every block uses its slice of the same donor draws.
    draws = len(multipliers[0])
    batch = max(1, 1_000_000 // np.prod(arms[0].shape[1:]))
    if batch >= draws:
        return _features(arms, missing, structural, multipliers, weight)
    blocks = [_features(arms, missing, structural, [z[start:start+batch] for z in multipliers], weight)
              for start in range(0, draws, batch)]
    result = blocks[0].copy()
    for key in ('u2', 'v2', 'ratio_error'):
        result[key] = np.concatenate([row[key] for row in blocks])
    return result


def _largest_gap(a, b, radius, ra, rb):
    """Maximize ||u'||²-||v'||² in a joint ball with marginal radius caps."""
    if radius == 0:
        return a*a - b*b
    # Spend distance shrinking ||v|| and increasing ||u||. After reaching
    # either marginal cap, extra movement in that block cannot help.
    hi = min(b, rb, radius)
    lo = min(hi, np.sqrt(max(0., radius**2 - ra**2)))
    for _ in range(40):
        s = (lo + hi) / 2
        gain = np.sqrt(max(0., radius**2 - s*s))
        if gain * (b - s) > s * (a + gain):
            lo = s
        else:
            hi = s
    shrink = (lo + hi) / 2
    grow = min(ra, np.sqrt(max(0., radius**2 - shrink**2)))
    return (a + grow)**2 - (b - shrink)**2


def _project(parts, critical, scales, bmax, alpha, maps):
    a, b = [np.sqrt(sum(row[k] for row in parts)) for k in ('occupancy', 'molecular')]
    ru, rv, radius, logratio = critical * np.asarray(scales)
    # In a smooth block with vanishing first derivative, the remainder can be
    # order n^-1. This o(n^-1/2) floor protects that block when its estimated
    # first-order radius vanishes, including with exact donor pairing.
    remainder = bmax**.75
    ru = max(ru, remainder) if any(row['occupancy_states'] for row in parts) else 0.
    rv = max(rv, remainder) if any(row['molecular_states'] for row in parts) else 0.
    radius = max(radius, remainder)
    logratio = max(logratio, remainder)
    # All possible subsets across strata are covered before selecting a sparse
    # residual. Structural labels cannot enter. Multiplicity also covers maps.
    log_tests = np.log(4 * maps / alpha)
    # Reserve half of each tail budget for its fixed structural subset. When
    # the fitted omission is exactly that subset, it needs no search penalty.
    fixed_log = log_tests + np.log(2.)
    subset_log = fixed_log + np.log(2.) * sum(row['active_states'] for row in parts)
    def tail(which, present):
        threshold = fixed_log if all(p['fixed_tail'][which] for p in parts) else subset_log
        return _mass_upper(sum(p['omitted_' + which] for p in parts), bmax, threshold) if present else 0.
    o_tail, m_tail = [any(p[k + '_tail'] for p in parts) for k in ('occupancy', 'molecular')]
    to, tm = tail('occupancy', o_tail), tail('molecular', m_tail)
    tt = tail('total', o_tail or m_tail)
    ratio = max(p['ratio'] for p in parts)
    missing = sum(row['missing_fraction'] for row in parts)
    # For incomplete sublaws, true molecular H² <= observed sublaw H² + D,
    # D = sum w sqrt(ab)(r_A+r_B)/2. The molecular vector changes in norm
    # by at most sqrt(2D), from ||sqrt(f+dr)-sqrt(f)||² <= sum dr.
    d = 0.
    if ratio:
        hi_mass = _mass_upper(missing, bmax, log_tests)
        d = min(1., ratio * np.exp(min(logratio, 50.)) * hi_mass) if logratio < 50 else 1.
    u_lo, u_hi = max(0., a-ru)**2, (a+ru)**2
    v_hi = (b+rv)**2
    v_lo = max(0., b-rv-np.sqrt(2*d))**2
    loss = v_hi - max(0., b+rv-np.sqrt(2*d))**2
    total_norm = np.hypot(a, b)
    gap_lo = -_largest_gap(b, a, radius, rv, ru) - d - tm
    gap_hi = _largest_gap(a, b, radius, ru, rv) + loss + to
    limits = {'occupancy': [u_lo, u_hi + to], 'molecular': [v_lo, v_hi + d + tm],
              'total': [max(u_lo+v_lo, max(0., total_norm-radius)**2-loss),
                        min((total_norm+radius)**2, u_hi+v_hi) + d + tt],
              'occupancy_minus_molecular': [max(gap_lo, u_lo-v_hi-d-tm), min(gap_hi, u_hi+to-v_lo)]}
    return {'intervals': {k: np.clip(v, -1. if k == 'occupancy_minus_molecular' else 0., 1.).tolist()
                          for k, v in limits.items()},
            'response_radius': float(radius), 'unresolved_mass_upper': float(tt),
            'missing_molecular_penalty_upper': float(d),
            'strata': [{k: p[k] for k in ('occupancy_states', 'molecular_states', 'effective_donor_threshold')}
                       for p in parts]}


def _fallback_intervals(bounds):
    intervals = {k: bounds[k] for k in ('occupancy', 'molecular', 'total')}
    intervals['occupancy_minus_molecular'] = [bounds['occupancy'][0]-bounds['molecular'][1],
                                             bounds['occupancy'][1]-bounds['molecular'][0]]
    return intervals


def _report(reports, confidence, draws, clusters):
    intervals = {k: [min(row['intervals'][k][0] for row in reports.values()),
                     max(row['intervals'][k][1] for row in reports.values())] for k in METRICS}
    witnesses = {k: {label: [name for name, row in reports.items() if np.isclose(row['intervals'][k][i],
                                              intervals[k][i], rtol=1e-12, atol=1e-14)]
                     for i, label in enumerate(('lower', 'upper'))} for k in METRICS}
    statuses = set(r['status'] for r in reports.values())
    gap = intervals['occupancy_minus_molecular']
    return {'method': 'joint donor-cluster multiplier response ball with bounded residual mass',
            'status': next(iter(statuses)) if len(statuses) == 1 else 'mixed_map_coverage',
            'coverage': ('finite_sample' if statuses == {'finite_sample_fallback'} else
                         'pointwise_asymptotic_with_finite_sample_mass_protection'),
            'confidence': confidence, 'multiplier_draws': draws, 'unique_donor_clusters': clusters,
            'scale_pilot_draws': 64 if draws else 0,
            'critical_value_calibration': 'independent multiplier pilot and finite-draw order statistic' if draws else None,
            'intervals': intervals, 'mappings': reports, 'mapping_witnesses': witnesses,
            'nominal_dominant_source': 'occupancy' if gap[0] > 0 else 'molecular' if gap[1] < 0 else None,
            'dominant_source': None}


def direct_population_inference(bundles, ids, weights, finite, confidence, seed, draws=499):
    """Joint vector inference under fixed, finite-dimensional positive support.

    The regular vectors use a donor-cluster Gaussian multiplier approximation.
    Coverage is pointwise asymptotic, including equality of the response vectors.
    Uniform one-sided bounded-donor limits protect omitted states. Fixed
    strata, mappings, independent biological clusters and growing balanced arm
    sample sizes are required. Fallback bounds retain their finite-sample level.
    """
    numbers = {}
    index = [[np.array([numbers.setdefault((j//2, d), len(numbers)) for d in arm])
              for j, arm in enumerate(s)] for s in ids]
    alpha = 1. - confidence
    min_n = min(len(a) for s in index for a in s)
    if min_n < 8 or draws * alpha / 3 < 4:
        reason = ('fewer than eight donors in a target stratum arm' if min_n < 8 else
                  'too few simulated draws in the requested multiplier tail')
        return _report({k: {'status': 'finite_sample_fallback', 'reason': reason,
                            'intervals': _fallback_intervals(bounds)} for k, bounds in finite.items()},
                       confidence, 0, len(numbers))
    coeff = np.zeros(len(numbers))
    for weight, arms in zip(weights, index):
        for arm in arms:
            np.add.at(coeff, arm, weight / (4 * len(arm)))
    rng = np.random.default_rng(seed)
    pilot = 64
    gaussian = rng.standard_normal((pilot + draws, len(numbers)))
    z = [[gaussian[:, arm] for arm in arms] for arms in index]
    by_map, studentizers, max_score = {}, {}, np.zeros(draws)
    with threadpool_limits(limits=1, user_api='blas'):
        for name, (strata, structural, missing) in bundles.items():
            parts = [_bounded_draws(s, None if missing is None else missing[k], structural, z[k], weights[k])
                     for k, s in enumerate(strata)]
            u2, v2 = (sum(p[k] for p in parts) for k in ('u2', 'v2'))
            columns = np.stack((np.sqrt(u2), np.sqrt(v2), np.sqrt(u2+v2),
                                np.maximum.reduce([p['ratio_error'] for p in parts])), axis=1)
            # Conditional on this independent pilot, the scale is fixed for
            # the calibrating errors and for the target Gaussian error.
            rms = np.sqrt(np.mean(columns[:pilot]**2, axis=0))
            calibration = columns[pilot:]
            scores = np.divide(calibration, rms, out=np.zeros_like(calibration), where=rms > 0)
            max_score = np.maximum(max_score, np.max(scores, axis=1))
            studentizers[name], by_map[name] = rms, parts
    # Reserve a third of the family error for each of the multiplier, mass
    # and fallback procedures. Selecting the fallback after seeing a map's
    # variation then preserves simultaneous coverage across mixed map families.
    rank = int(np.ceil((draws + 1) * (1 - alpha/3))) - 1
    critical = np.partition(max_score, rank)[rank]
    critical *= t.ppf(1-alpha/6, min_n-1) / norm.ppf(1-alpha/6)
    reports = {}
    for name, parts in by_map.items():
        if not np.any(studentizers[name][:2] > 1e-15):
            from .population_inference import infer_population
            strata, structure, missing = bundles[name]
            bounds = infer_population(strata, [0] * structure.shape[1], weights, confidence=1-alpha/3,
                                      n_mappings=len(bundles), structural_zeros=structure, donor_ids=ids,
                                      split_repeats=0, missing_mass=missing)['energy_intervals']
            reports[name] = {'status': 'finite_sample_fallback', 'intervals': _fallback_intervals(bounds),
                             'reason': 'no replicated variation in the regular response vectors'}
        else:
            reports[name] = _project(parts, critical, studentizers[name], np.max(coeff), alpha/3, len(bundles))
            reports[name]['status'] = 'asymptotic_with_mass_bounds'
    return _report(reports, confidence, draws, len(numbers))
