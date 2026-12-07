"""Sensitivity to unobserved subpopulations of entire biological donor profiles."""

import numpy as np

from .population_inference import _Box, _average, _prob_product, _scaled_contrast, _simplex


def _sign(interval):
    tol = 32 * np.finfo(float).eps
    return "occupancy" if interval[0] > tol else "molecular" if interval[1] < -tol else None


def _design(populations, groups, weights, confidence):
    # Strata/arms sampled on a common biological unit share one exceptional
    # membership indicator. Conditional on the observed design, each unique
    # incidence pattern is a population of independent donor trajectories.
    members = {}
    identifiers = [pop.obs.donor_id.to_numpy() for pop in populations]
    for k, key in enumerate(weights):
        for j, rows in enumerate(groups[key]):
            side = j // 2
            for row in rows:
                donor = (side, identifiers[side][row])
                members.setdefault(donor, {})[k, j] = row
    patterns = {}
    for (side, donor), profile in members.items():
        patterns.setdefault((side, tuple(profile)), []).append(profile)
    alpha = 1.0 - confidence
    output, blocks = [], []
    for i, ((side, positions), trajectories) in enumerate(patterns.items()):
        n = len(trajectories)
        upper = -np.expm1(np.log(alpha) / n)
        pop = populations[side]
        output.append(
            {
                "pattern": i,
                "species": pop.species,
                "donors": n,
                "strata_and_conditions": [[k, j % 2] for k, j in positions],
                "pointwise_prevalence_upper": float(-np.expm1(np.log(alpha) / n)),
                "simultaneous_prevalence_upper": float(upper),
                "bonferroni_prevalence_upper": float(-np.expm1(np.log(alpha / len(patterns)) / n)),
            }
        )
        for k, j in positions:
            rows = [r[k, j] for r in trajectories]
            frac = n / len(groups[list(weights)[k]][j])
            joint = np.asarray(pop.joint)[rows].mean(axis=0)
            missing = (
                np.zeros(joint.shape[0])
                if pop.missing_mass is None
                else np.asarray(pop.missing_mass)[rows].mean(axis=0)
            )
            blocks.append(
                {
                    "pattern": i,
                    "k": k,
                    "j": j,
                    "fraction": frac,
                    "upper": float(upper),
                    "donors": n,
                    "joint": joint,
                    "missing": missing,
                }
            )
    return output, blocks


def _laws(populations, blocks, n_strata, caps=None):
    def allocate():
        return [
            [
                np.zeros(np.shape(p.joint)[1:], dtype=float)
                for p in (populations[0], populations[0], populations[1], populations[1])
            ]
            for _ in range(n_strata)
        ]

    ordinary, floor = allocate(), allocate()
    missing = [[np.zeros(x.shape[0]) for x in row] for row in ordinary]
    residual = np.zeros((n_strata, 4))
    for block in blocks:
        k, j = block["k"], block["j"]
        fraction = block["fraction"]
        eps = block["upper"] if caps is None else caps[block["pattern"]]
        ordinary[k][j] += fraction * block["joint"]
        floor[k][j] += fraction * (1 - eps) * block["joint"]
        missing[k][j] += fraction * (1 - eps) * block["missing"]
        residual[k, j] += fraction * eps
    return ordinary, floor, missing, residual


def _state_energy(box):
    return np.stack(
        [np.maximum(np.maximum(box.lo, -box.hi), 0.0) ** 2, np.maximum(box.lo**2, box.hi**2)], axis=-1
    )


def _outer_gap(floors, missing, residual, kernels, allowed, *, details):
    """Conservative enclosure of the coupled simplex sensitivity model in one stratum."""
    masses, laws = [], []
    for h, (native, m, eps) in enumerate(zip(floors, missing, residual)):
        k = kernels[h // 2]
        x = k.T @ native
        m = m @ k
        p = x.sum(axis=1) + m
        active = k[allowed[h // 2]]
        # One native atom carries a whole donor's exceptional mass. Its mapped
        # image gives bounds even for a fractional correspondence kernel.
        extra = eps * active.max(axis=0)
        mass = _simplex(_Box(p + eps * active.min(axis=0), p + extra))
        denom = (p + extra)[:, None]
        lo = np.divide(x, denom, out=np.zeros_like(x), where=denom > 0)
        hi = np.divide(x + (m + extra)[:, None], denom, out=np.ones_like(x), where=denom > 0)
        masses.append(mass)
        laws.append(_simplex(_Box(np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0))))
    a, b = _average(masses[1], masses[2]), _average(masses[3], masses[0])
    f, g = _average(laws[1], laws[2]), _average(laws[3], laws[0])
    # Use both gap identities, O-M and 1 - sum sqrt(ab)(1+H²(F,G)).
    occ_by_state = _state_energy(_scaled_contrast(a, b))
    occ = occ_by_state.sum(axis=0)
    local = np.minimum(_state_energy(_scaled_contrast(f, g)).sum(axis=1), 1.0)
    geom = _prob_product(a, b)
    wl, wu = np.sqrt(geom.lo), np.sqrt(geom.hi)
    mol_by_state = np.column_stack((wl * local[:, 0], wu * local[:, 1]))
    mass = _average(a, b)
    gap_lo = np.maximum(occ_by_state[:, 0] - mol_by_state[:, 1], mass.lo - wu * (1 + local[:, 1]))
    gap_hi = np.minimum(occ_by_state[:, 1] - mol_by_state[:, 0], mass.hi - wl * (1 + local[:, 0]))
    lower = max(-1.0, gap_lo.sum(), occ[0] - wu @ local[:, 1], 1 - wu @ (1 + local[:, 1]))
    upper = min(1.0, gap_hi.sum(), occ[1] - wl @ local[:, 0], 1 - wl @ (1 + local[:, 0]))
    if not details:
        return np.array([lower, upper]), None
    return np.array([lower, upper]), {
        "occupancy_by_state": occ_by_state.tolist(),
        "molecular_by_state": mol_by_state.tolist(),
        "mean_mass_by_state": np.column_stack((mass.lo, mass.hi)).tolist(),
        "gap_by_state": np.column_stack((gap_lo, gap_hi)).tolist(),
    }


def _attained_gap(arms):
    joint = np.maximum(np.asarray(arms), 0.0)
    p = joint.sum(axis=2)
    a, b = (p[1] + p[2]) / 2, (p[3] + p[0]) / 2
    if np.any((a * b > 0) & np.any(p == 0, axis=0)) and joint.shape[2] > 1:
        return None  # A usable witness must identify the reported sign.
    f = np.divide(joint, p[:, :, None], out=np.zeros_like(joint), where=p[:, :, None] > 0)
    fa, fb = (f[1] + f[2]) / 2, (f[3] + f[0]) / 2
    occ = 0.5 * np.square(np.sqrt(a) - np.sqrt(b)).sum()
    mol = 0.5 * np.sqrt(a * b) @ np.square(np.sqrt(fa) - np.sqrt(fb)).sum(axis=1)
    return float(occ - mol)


def _candidates(joint, allowed):
    """Feasible native donor profiles for a constructive (nonexhaustive) search."""
    states, bins = joint.shape
    p = joint.sum(axis=1)
    cond = np.divide(
        joint, p[:, None], out=np.broadcast_to(joint.sum(axis=0), joint.shape).copy(), where=p[:, None] > 0
    )
    # Include low-abundance states even when the routine panels are large.
    eligible = np.flatnonzero(allowed)
    if len(eligible) > 16:
        order = eligible[np.argsort(p[eligible])]
        eligible = np.concatenate((order[:8], order[-8:]))
    atoms = np.arange(bins)
    if bins > 12:
        order = np.argsort(joint.sum(axis=0))
        atoms = np.concatenate((order[:6], order[-6:]))
    for s in eligible:
        x = np.zeros((states, bins))
        x[s] = cond[s]
        yield x
    for atom in atoms:
        x = np.zeros((states, bins))
        x[:, atom] = p
        yield x
    for s in eligible:
        for atom in atoms:
            x = np.zeros((states, bins))
            x[s, atom] = 1.0
            yield x


def _witness(ordinary, blocks, kernels, allowed, weights, nominal):
    """Keep one replacement trajectory per design pattern, then shrink it to a strict reversal."""
    target = -1.0 if nominal == "occupancy" else 1.0
    base = [[kernels[j // 2].T @ arm for j, arm in enumerate(row)] for row in ordinary]
    modified = [[arm.copy() for arm in row] for row in base]
    before = [_attained_gap(row) for row in base]
    if any(v is None for v in before):
        return None
    n_patterns = len({b["pattern"] for b in blocks})
    accepted = []
    # First try a counterexample concentrated in a single observation pattern.
    # Then distribute the joint negative-log detection budget equally across
    # all patterns and allow several native trajectories to change together.
    for single in [True, False]:
        scores = np.array(before)
        modified = [[arm.copy() for arm in row] for row in base]
        accepted = []
        for block in blocks:
            k, j = block["k"], block["j"]
            original = modified[k][j].copy()
            kernel = kernels[j // 2]
            eps = block["upper"] if single else -np.expm1(np.log1p(-block["upper"]) / n_patterns)
            blend = block["fraction"] * eps
            best, best_score = None, scores[k]
            for candidate in _candidates(block["joint"], allowed[j // 2]):
                modified[k][j] = original + blend * (kernel.T @ (candidate - block["joint"]))
                value = _attained_gap(modified[k])
                if value is not None and target * (value - best_score) > 1e-12:
                    best, best_score = candidate, value
            if best is None:
                modified[k][j] = original
                continue
            modified[k][j] = original + blend * (kernel.T @ (best - block["joint"]))
            old_score, scores[k] = scores[k], best_score
            if target * (weights @ scores) > 1e-9:
                accepted.append((block, best, eps))
                break
            if single:
                scores[k] = old_score
                modified[k][j] = original
            else:
                accepted.append((block, best, eps))
        if target * (weights @ scores) > 1e-9:
            break
    if not accepted or target * (weights @ scores) <= 1e-9:
        return None

    def score(scale):
        return float(
            weights
            @ [
                _attained_gap([x + scale * (y - x) for x, y in zip(start, end)])
                for start, end in zip(base, modified)
            ]
        )

    # Report a reproducible strict witness close to, but beyond, a sign change.
    # This is an upper bound on the breakdown prevalence, not a global minimum.
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if target * score(mid) > 1e-9:
            hi = mid
        else:
            lo = mid
    scale = min(1.0, hi + 0.05 * (1 - hi))
    if target * score(scale) <= 1e-9:
        scale = hi
    profiles = []
    log_prob = {}
    for block, q, eps in accepted:
        log_prob[block["pattern"]] = block["donors"] * np.log1p(-scale * eps)
        profiles.append(
            {
                "pattern": block["pattern"],
                "stratum": block["k"],
                "condition": block["j"] % 2,
                "prevalence": scale * eps,
                "joint_native": q.tolist(),
            }
        )
    return {
        "gap": score(scale),
        "prevalence": max(b["prevalence"] for b in profiles),
        "all_ordinary_probability": float(np.exp(sum(log_prob.values()))),
        "profiles": profiles,
        "other_pattern_entries": "ordinary empirical profile means",
    }


def rare_donor_guard(direct, populations, groups, weights, kernels_by_map, finite, *, refinement_maps=()):
    """Guard decisions and stress the empirical donor trajectories with arbitrary replacements.

    The prevalence cutoff is the inversion of (1-epsilon)^n for zero detections
    of a *prespecified* exceptional class. It does not bound all donor profiles
    absent from a finite sample. The joint budget allows a separate prevalence
    in each donor observation pattern. Within a pattern a single latent indicator
    applies to all its repeated observations. The conditional stress analysis
    fixes the ordinary trajectory distribution at its empirical law and does
    not estimate the unseen class. The finite-sample sign certificate uses the
    separate simultaneous bounded-donor region for arbitrary profile variation.
    """
    confidence = direct["confidence"]
    patterns, blocks = _design(populations, groups, weights, confidence)
    ordinary, _, _, _ = _laws(populations, blocks, len(weights))
    # Under zero detections, -sum n_p log(1-eps_p) <= -log(alpha). At most
    # one pattern may consume over half the total budget. These boxes enclose
    # the exact joint set. Large pattern families use the unconstrained marginal
    # projections for a cheaper conservative enclosure.
    caps = np.array([p["simultaneous_prevalence_upper"] for p in patterns])
    enclosures = []
    if len(patterns) <= 12:
        for i in range(len(patterns)):
            upper = -np.expm1(0.5 * np.log1p(-caps))
            upper[i] = caps[i]
            enclosures.append(upper)
    else:
        enclosures.append(caps)
    w = np.array(list(weights.values()))
    allowed = [np.array([s not in pop.bookkeeping_states for s in pop.states]) for pop in populations]
    nominal = _sign(direct["intervals"]["occupancy_minus_molecular"])
    per_map = {name: [np.inf, -np.inf] for name in kernels_by_map}
    components = {name: [] for name in refinement_maps}
    for upper in enclosures:
        _, floor, missing, residual = _laws(populations, blocks, len(weights), upper)
        for name, kernels in kernels_by_map.items():
            limits, details = zip(
                *[
                    _outer_gap(row, m, e, kernels, allowed, details=name in components)
                    for row, m, e in zip(floor, missing, residual)
                ]
            )
            bounds = w @ np.stack(limits)
            if name in components:
                components[name].append({"pattern_prevalence_upper": upper.tolist(), "strata": list(details)})
            per_map[name] = [min(per_map[name][0], bounds[0]), max(per_map[name][1], bounds[1])]
    witness = None
    for name, kernels in kernels_by_map.items():
        bounds = per_map[name]
        # Ordinary unmeasured cells can impose lower-depth constraints. Witnesses
        # are constructed here only for fully measured empirical trajectories.
        if (
            nominal is not None
            and witness is None
            and _sign(bounds) != nominal
            and not any(np.any(b["missing"]) for b in blocks)
        ):
            witness = _witness(ordinary, blocks, kernels, allowed, w, nominal)
            if witness is not None:
                witness["mapping"] = name
    stress = [min(v[0] for v in per_map.values()), max(v[1] for v in per_map.values())]
    finite_gaps = {
        k: [v["occupancy"][0] - v["molecular"][1], v["occupancy"][1] - v["molecular"][0]]
        for k, v in finite.items()
    }
    certificate = [min(v[0] for v in finite_gaps.values()), max(v[1] for v in finite_gaps.values())]
    stress_sign = _sign(stress)
    status = (
        "no_nominal_ordering"
        if nominal is None
        else "reversal_exhibited"
        if witness is not None
        else "sign_preserved_over_model"
        if stress_sign == nominal
        else "not_resolved"
    )
    safe, attained = None, None if witness is None else witness["prevalence"]
    if nominal is not None:
        if stress_sign == nominal:
            safe = float(caps.max())
        else:
            # A rectangular relaxation is sufficient for a certified lower
            # bound on breakdown. Each checked radius bounds every pattern;
            # candidates must also obey the joint zero-detection budget.
            low, high = 0.0, attained if attained is not None else caps.max()
            for step in range(11):
                radius = 0.0 if step == 0 else (low + high) / 2
                _, lf, lm, le = _laws(populations, blocks, len(weights), np.minimum(caps, radius))
                preserves = all(
                    _sign(
                        w
                        @ np.stack(
                            [
                                _outer_gap(x, m, e, ks, allowed, details=False)[0]
                                for x, m, e in zip(lf, lm, le)
                            ]
                        )
                    )
                    == nominal
                    for ks in kernels_by_map.values()
                )
                if preserves:
                    low = safe = float(radius)
                elif step == 0:
                    break
                else:
                    high = radius
    dominant = nominal if nominal == stress_sign == _sign(certificate) else None
    direct["nominal_dominant_source"] = nominal
    direct["dominant_source"] = dominant
    direct["guarded_decision"] = {
        "dominant_source": dominant,
        "status": "certified" if dominant else "unresolved",
        "confidence": confidence,
        "finite_sample_interval": certificate,
        "finite_sample_intervals_by_mapping": finite_gaps,
        "sign_error_control": "finite_sample_for_fixed_maps_and_independent_donor_clusters",
    }
    direct["rare_donor_sensitivity"] = {
        "patterns": patterns,
        "gap_outer_interval": stress,
        "gap_outer_intervals_by_mapping": per_map,
        "component_enclosures_by_mapping": components,
        "status": status,
        "reversal_witness": witness,
        "model": "prespecified unseen class; empirical ordinary donor trajectories; arbitrary joint replacement",
        "prevalence_calibration": "zero detections; product of all-ordinary probabilities across independent donor patterns >= 1-confidence",
        "minimum_all_ordinary_probability": 1 - confidence,
        "outer_boxes": len(enclosures),
        "breakdown_prevalence": {
            "scale": "largest exceptional prevalence across observation patterns",
            "sign_certified_through": safe,
            "feasible_reversal_at": attained,
        },
        "scope": "conditional sensitivity envelope, separate from donor-sampling confidence",
        "detection_assumption": "A prevalence confidence interpretation requires a prespecified class that would be recognized if sampled.",
    }
    return direct
