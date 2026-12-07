"""Donor-level finite-sample uncertainty for labelled population comparisons."""

from dataclasses import dataclass

import numpy as np
from scipy.special import rel_entr


@dataclass(frozen=True)
class _Box:
    lo: np.ndarray
    hi: np.ndarray

    def __getitem__(self, key):
        return _Box(self.lo[key], self.hi[key])

    def json(self):
        return {"lower": self.lo.tolist(), "upper": self.hi.tolist()}


def _bounded_means(samples, log_factor):
    """Intersect KL-Hoeffding with variance-sensitive empirical Bernstein bounds."""
    n = len(samples)
    mean = np.clip(samples.mean(axis=0), 0., 1.)
    if log_factor is None:
        return _Box(mean, mean)
    radius = log_factor / n
    endpoints = []
    for left_tail in (True, False):
        left = np.zeros_like(mean) if left_tail else mean.copy()
        right = mean.copy() if left_tail else np.ones_like(mean)
        for _ in range(42):
            mid = (left + right) / 2
            kl = rel_entr(mean, mid) + rel_entr(1. - mean, 1. - mid)
            move_left = kl > radius if left_tail else kl <= radius
            left = np.where(move_left, mid, left)
            right = np.where(move_left, right, mid)
        endpoints.append(left if left_tail else right)
    lower, upper = endpoints
    if n > 1:
        # Maurer & Pontil (2009), theorem 11, applies to independent,
        # non-identically distributed donors. Half the family error budget is
        # reserved for the two-sided variance-sensitive bound.
        bernstein_log = log_factor + np.log(2.)
        rad = np.sqrt(2. * samples.var(axis=0, ddof=1) * bernstein_log / n)
        rad += 7. * bernstein_log / (3. * (n - 1))
        lower = np.maximum(lower, mean - rad)
        upper = np.minimum(upper, mean + rad)
    return _Box(lower, upper)


def _simplex(box):
    """Coordinate projections using both the given boxes and their complements."""
    lo = np.maximum(box.lo, 1 - (box.hi.sum(axis=-1, keepdims=True) - box.hi))
    hi = np.minimum(box.hi, 1 - (box.lo.sum(axis=-1, keepdims=True) - box.lo))
    # Preserve closed intervals even if summing probabilities loses a few ulps.
    return _Box(np.clip(np.minimum(lo, box.hi), 0., 1.), np.clip(np.maximum(hi, box.lo), 0., 1.))


def _conditional(joint, mass):
    lo = np.divide(joint.lo, mass.hi, out=np.zeros_like(joint.lo), where=mass.hi > 0)
    hi = np.divide(joint.hi, mass.lo, out=np.ones_like(joint.hi), where=mass.lo > 0)
    return _Box(np.clip(lo, 0., 1.), np.clip(hi, 0., 1.))


def _average(a, b):
    return _Box((a.lo + b.lo) / 2, (a.hi + b.hi) / 2)


def _prob_product(a, b):
    return _Box(a.lo * b.lo, a.hi * b.hi)


def _scaled_contrast(a, b, overlap=None):
    lo = (np.sqrt(a.lo) - np.sqrt(b.hi)) / np.sqrt(2.)
    hi = (np.sqrt(a.hi) - np.sqrt(b.lo)) / np.sqrt(2.)
    if overlap is not None:
        # The scale is the square root of the geometric-mean mass.
        lo *= np.where(lo < 0, overlap.hi, overlap.lo) ** .25
        hi *= np.where(hi < 0, overlap.lo, overlap.hi) ** .25
    return _Box(lo, hi)


def _energy(box, axis=None):
    lo = np.maximum(np.maximum(box.lo, -box.hi), 0.) ** 2
    hi = np.maximum(box.lo ** 2, box.hi ** 2)
    return np.clip(np.stack([lo.sum(axis=axis), hi.sum(axis=axis)], axis=-1), 0., 1.)


def _group_probabilities(donors, groups, structural, log_factor, missing=None):
    state = donors.sum(axis=2)
    if missing is not None:
        state = state + missing
    type_mass = np.column_stack([state[:, groups == t].sum(axis=1) for t in range(groups.max() + 1)])
    by_type = _bounded_means(type_mass, log_factor)
    impossible_types = np.bincount(groups, weights=~structural) == 0
    by_type.lo[impossible_types] = by_type.hi[impossible_types] = 0.
    by_state = _bounded_means(state, log_factor)
    by_state.lo[structural] = by_state.hi[structural] = 0.
    by_state = _simplex(by_state)
    joint_box = _bounded_means(donors, log_factor)
    if missing is not None:
        joint_box = _Box(joint_box.lo, _bounded_means(donors + missing[:, :, None], log_factor).hi)
    joint_box.lo[structural] = joint_box.hi[structural] = 0.
    cond = _simplex(_conditional(joint_box, by_state[:, None]))
    return _simplex(by_type), by_state, cond


def _stratum_vectors(arms, groups, structural, log_factor, kernels, missing=None, outcomes=None):
    missing = [None] * 4 if missing is None else missing
    partial = np.logical_or.reduce([m.sum(axis=0) > 0 for m in missing if m is not None]) if missing[0] is not None else False
    arms = [_group_probabilities(d, groups, mask, log_factor, m) for d, mask, m in zip(arms, structural, missing)]
    a, b = [tuple(_average(x, y) for x, y in zip(arms[i], arms[j])) for i, j in ((1, 2), (3, 0))]
    ta, sa, fa = a
    tb, sb, fb = b
    # A zero mass admits an arbitrary conditional law in its own arm.
    # Averaging its interval with the other arm retains the known mixture half.
    unresolved = (np.logical_or.reduce([arm[1].lo <= 0 for arm in arms]) | partial) & (fa.lo.shape[1] > 1)
    ca, cb = _conditional(sa, ta[groups]), _conditional(sb, tb[groups])
    for t in np.unique(groups):
        same_type = groups == t
        for law in (ca, cb):
            refined = _simplex(law[same_type])
            law.lo[same_type], law.hi[same_type] = refined.lo, refined.hi
    vectors = {
        "type": _scaled_contrast(ta, tb),
        "within_type": _scaled_contrast(ca, cb, _prob_product(ta, tb)[groups]),
        "occupancy": _scaled_contrast(sa, sb),
        "molecular": _scaled_contrast(fa, fb, _prob_product(sa, sb)[:, None]),
        "total": _scaled_contrast(_prob_product(sa[:, None], fa), _prob_product(sb[:, None], fb)),
    }
    for name, kernel in kernels.items():
        thin_a = _simplex(_Box(fa.lo @ kernel, fa.hi @ kernel))
        thin_b = _simplex(_Box(fb.lo @ kernel, fb.hi @ kernel))
        vectors[name] = _scaled_contrast(thin_a, thin_b, _prob_product(sa, sb)[:, None])
    sampling_bands = None
    if log_factor is not None:
        # These bands display biological non-detection directly on the original
        # arm scale as well as the signed response before reference transport.
        disease_response = []
        for control, case in ((arms[0], arms[1]), (arms[2], arms[3])):
            disease_response.append({name: _Box(y.lo - x.hi, y.hi - x.lo).json()
                                     for name, x, y in zip(("type", "state", "conditional"), control, case)})
        sampling_bands = {"arm_state_mass": [arm[1].json() for arm in arms],
                          "species_response": disease_response}
        if outcomes is not None:
            from .biological_bounds import biological_component_bounds
            from .shallow import _hellinger_boxes
            full = _hellinger_boxes(fa.lo, fa.hi, fb.lo, fb.hi)
            components = biological_component_bounds(fa.lo, fa.hi, fb.lo, fb.hi, outcomes, full)
            weights = np.sqrt(np.column_stack((sa.lo * sb.lo, sa.hi * sb.hi)))
            sampling_bands["biological_bounds_by_state"] = {
                key: (value * weights).tolist() for key, value in components.items()}
    possible_overlap = ~(structural[1] & structural[2]) & ~(structural[0] & structural[3])
    return vectors, unresolved & possible_overlap, _prob_product(sa, sb), sampling_bands


def _stratum_energies(vectors, overlap, exact_first=False, exact_second=False):
    energies = {name: _energy(v) for name, v in vectors.items()}
    for key in ("molecular", "depth_one", "depth_two"):
        if key in energies:
            # No state's molecular Hellinger distance can exceed one.
            v = vectors[key]
            energies[key][1] = min(energies[key][1], np.minimum(
                np.maximum(v.lo ** 2, v.hi ** 2).sum(axis=1), np.sqrt(overlap.hi)
            ).sum())
    # Using both exact closures improves bounds when some coordinates are on a boundary.
    for key, parts in (("occupancy", ("type", "within_type")), ("total", ("occupancy", "molecular"))):
        summed = energies[parts[0]] + energies[parts[1]]
        energies[key] = np.array([max(energies[key][0], summed[0]), min(energies[key][1], summed[1])])
    if "depth_one" in energies:
        first, second = energies.pop("depth_one"), energies.pop("depth_two")
        full = energies["molecular"]
        second = full if exact_second else second
        first = full if exact_first else first
        energies["molecular_mean"] = np.array([first[0], min(first[1], second[1], full[1])])
        for key, finer, coarser, same in (("molecular_second_order", second, first, exact_first),
                                           ("molecular_higher_order", full, second, exact_second)):
            energies[key] = np.zeros(2) if same else np.array([
                max(0., finer[0] - coarser[1]), min(full[1], max(0., finer[1] - coarser[0]))])
    return {k: np.clip([min(v), max(v)], 0., 1.) for k, v in energies.items()}


def _split_designs(ids, rng):
    # A recurring donor gets the same fold in both arms and all strata. Balancing
    # by the observed design pattern does not inspect the donor's measurements.
    patterns = {}
    for k, arms in enumerate(ids):
        for j, arm in enumerate(arms):
            for donor in arm:
                patterns.setdefault((j // 2, donor), []).append((k, j))
    by_pattern = {}
    for donor, pattern in patterns.items():
        by_pattern.setdefault((donor[0], tuple(pattern)), []).append(donor)
    assignment = {}
    for donors in by_pattern.values():
        start = int(rng.integers(2))
        for i, index in enumerate(rng.permutation(len(donors))):
            assignment[donors[index]] = (start + i) % 2
    return [[np.array([assignment[(j // 2, donor)] for donor in arm])
             for j, arm in enumerate(arms)] for arms in ids]


def _split_energies(strata, ids, groups, structural, weights, kernels, repeats, seed, missing=None):
    rng = np.random.default_rng(seed)
    draws = []
    missing_molecular = np.zeros((len(strata), len(groups)), dtype=bool)
    molecular_by_state = np.zeros((len(strata), len(groups)))
    for _ in range(repeats):
        split = _split_designs(ids, rng)
        if any(np.unique(row).size < 2 for arms in split for row in arms):
            continue
        aggregate = {}
        for k, (arms, labels) in enumerate(zip(strata, split)):
            fitted = [_stratum_vectors([arm[fold == i] for arm, fold in zip(arms, labels)],
                                       groups, structural[k], None, kernels, None if missing is None else
                                       [m[fold == i] for m, fold in zip(missing[k], labels)]) for i in (0, 1)]
            left, right = fitted[0][0], fitted[1][0]
            missing_molecular[k] |= fitted[0][1] | fitted[1][1]
            molecular_by_state[k] += np.sum(left["molecular"].lo * right["molecular"].lo, axis=1)
            for key in ("type", "within_type", "molecular", *kernels):
                product = np.sum(left[key].lo * right[key].lo)
                aggregate[key] = aggregate.get(key, 0.) + weights[k] * product
        draws.append(aggregate)
    if not draws:
        return {}, 0, [[None] * len(groups) for _ in strata]
    values = {k: float(np.mean([s[k] for s in draws])) for k in draws[0]}
    values["occupancy"] = values["type"] + values["within_type"]
    values["total"] = values["occupancy"] + values["molecular"]
    if kernels:
        first, second = values.pop("depth_one"), values.pop("depth_two")
        values.update(molecular_mean=first, molecular_second_order=second - first,
                      molecular_higher_order=values["molecular"] - second)
    if missing_molecular.any():
        # Discarding splits based on whether rare states occurred would select on
        # outcomes. Return only the sources estimated on every usable design.
        for key in values:
            if key.startswith("molecular") or key == "total":
                values[key] = None
    per_state = [[None if missing else float(value / len(draws)) for missing, value in zip(mask, row)]
                 for mask, row in zip(missing_molecular, molecular_by_state)]
    return values, len(draws), per_state


def infer_population(strata, types, weights, *, confidence=.95, n_mappings=1,
                     structural_zeros=None, donor_ids=None, split_repeats=16, seed=0,
                     outcomes=None, missing_mass=None):
    """Project simultaneous bounded-donor mean regions through the population model.

    Each stratum supplies independent donor joint probability arrays (donors ×
    states × outcomes) within A0, A1, B0 and B1. Repeated donors across arms
    are permitted. Supply their species-relative IDs for the independent split
    products. Without IDs, each row is assumed to be a different donor.
    Target weights, type hierarchy, support masks and maps must be fixed or
    learned independently of these estimation donors. Pass the total number of
    candidate maps to control familywise coverage across all candidates.

    Hoeffding's binary-KL bound applies to any [0,1] donor fraction, including
    a donor's cell and molecule sampling variation. Union bounds do not need
    independence across coordinates, strata, or arms. The projection uses no
    derivatives at zero. Only a predeclared structural zero is fixed at zero.

    The split cross-product removes the self-product noise term for independent
    split-vector estimates. Nonlinearity in square roots and conditional laws
    can still bias the split vectors, especially for sparse or unequal designs.
    The signed estimates are descriptive and the simultaneous intervals govern
    ordering claims. Each repeated split uses the same estimation donors.
    """
    strata = [tuple(np.asarray(a, dtype=float) for a in s) for s in strata]
    weights = np.asarray(weights, dtype=float)
    if not strata or any(len(s) != 4 for s in strata):
        raise ValueError("supply four arm arrays per stratum in A0, A1, B0, B1 order")
    first = strata[0][0]
    if first.ndim != 3 or min(first.shape) < 1:
        raise ValueError("each arm needs a donors by states by outcomes array")
    states, bins = first.shape[1:]
    if len(types) != states:
        raise ValueError("each state must have a declared type")
    type_index = {value: i for i, value in enumerate(dict.fromkeys(types))}
    groups = np.array([type_index[value] for value in types])
    if missing_mass is not None:
        missing_mass = [tuple(np.asarray(m, dtype=float) for m in s) for s in missing_mass]
        if len(missing_mass) != len(strata) or any(len(s) != 4 for s in missing_mass):
            raise ValueError("missing molecular mass must follow the four-arm stratum design")
    for k, arms in enumerate(strata):
        for j, arm in enumerate(arms):
            missing = 0.
            if missing_mass is not None:
                m = missing_mass[k][j]
                if m.shape != arm.shape[:2] or not np.isfinite(m).all() or (m < 0).any():
                    raise ValueError("missing molecular mass must be a nonnegative donor-by-state array")
                missing = m.sum(axis=1)
            if (arm.ndim != 3 or len(arm) == 0 or arm.shape[1:] != (states, bins)
                    or not np.isfinite(arm).all() or (arm < 0).any()
                    or not np.allclose(arm.sum(axis=(1, 2)) + missing, 1., rtol=0., atol=1e-9)):
                raise ValueError("every donor must supply a nonnegative unit-mass joint law")
    if (not 0 < confidence < 1 or not isinstance(n_mappings, (int, np.integer)) or n_mappings < 1
            or not isinstance(split_repeats, (int, np.integer)) or split_repeats < 0):
        raise ValueError("invalid confidence, number of candidate mappings or split repeats")
    if (weights.shape != (len(strata),) or not np.isfinite(weights).all() or (weights <= 0).any()
            or not np.isclose(weights.sum(), 1., rtol=0., atol=1e-9)):
        raise ValueError("supply positive target weights summing to one")
    if structural_zeros is None:
        structural_zeros = np.zeros((4, states), dtype=bool)
    structural = np.asarray(structural_zeros)
    if structural.dtype != bool or structural.shape not in ((4, states), (len(strata), 4, states)):
        raise ValueError("structural_zeros must be a Boolean arm by state mask, optionally by stratum")
    structural = np.broadcast_to(structural, (len(strata), 4, states))
    if any((a[:, mask] != 0).any() or (missing_mass is not None and (missing_mass[k][j][:, mask] != 0).any())
           for k, s in enumerate(strata) for j, (a, mask) in enumerate(zip(s, structural[k]))):
        raise ValueError("observed population mass violates a structural zero")
    if donor_ids is None:
        donor_ids = [[[(k, j, i) for i in range(len(a))] for j, a in enumerate(s)]
                     for k, s in enumerate(strata)]
    else:
        if len(donor_ids) != len(strata) or any(len(s) != 4 for s in donor_ids):
            raise ValueError("donor identifiers must follow the arm by stratum design")
        donor_ids = [[list(row) for row in s] for s in donor_ids]
        for arms, arm_ids in zip(strata, donor_ids):
            for a, ids in zip(arms, arm_ids):
                if len(ids) != len(a) or len(set(ids)) != len(ids):
                    raise ValueError("each arm needs a distinct ID for every donor row")
    kernels = {}
    depth = None
    if outcomes is not None:
        from .molecular_sampling import thinning_kernel
        outcomes = np.asarray(outcomes)
        if outcomes.ndim != 2 or len(outcomes) != bins:
            raise ValueError("outcome labels must agree with the molecular bins")
        depth = int(outcomes[0].sum())
        kernels = {name: thinning_kernel(outcomes, min(d, depth))
                   for name, d in (("depth_one", 1), ("depth_two", 2))}
    multiplicity = n_mappings * len(strata) * 4 * (states * bins * (1 + int(missing_mass is not None)) + states + len(type_index))
    log_factor = np.log(4 * multiplicity / (1. - confidence))
    energies, bands, unresolved = {}, [], []
    for k, (s, weight) in enumerate(zip(strata, weights)):
        vectors, unknown, overlap, sampling = _stratum_vectors(s, groups, structural[k], log_factor, kernels,
                                                              None if missing_mass is None else missing_mass[k],
                                                              outcomes=outcomes)
        bounds = _stratum_energies(vectors, overlap, depth == 1, depth in (1, 2))
        if outcomes is not None:
            for key, per_state in sampling["biological_bounds_by_state"].items():
                low, high = np.sum(per_state, axis=0)
                bounds[key] = np.clip([low, high], 0, bounds["molecular"][1])
            if depth == 1:
                bounds["molecular_location"] = bounds["molecular"].copy()
        for key, limits in bounds.items():
            energies[key] = energies.get(key, np.zeros(2)) + weight * limits
        per_state = _energy(vectors["molecular"], axis=1)
        per_state[:, 1] = np.minimum(per_state[:, 1], np.sqrt(overlap.hi))
        bands.append({**{key: v.json() for key, v in vectors.items()}, **sampling,
                      "molecular_energy_by_state": per_state.tolist()})
        unresolved.append(np.flatnonzero(unknown).tolist())
    reduced, n_used, split_values = _split_energies(strata, donor_ids, groups, structural, weights,
                                                   kernels, split_repeats, seed, missing_mass)
    for band, estimates in zip(bands, split_values):
        band["bias_reduced_molecular_by_state"] = estimates
    sources = ["type", "within_type", "molecular"]
    return {
        "confidence": float(confidence), "method": "simultaneous donor KL-Hoeffding and empirical Bernstein projection",
        **({"biological_interval_method": "Coordinate intervals for the transported count laws bound the "
            "linear, quadratic and additive projection norms on the common donor confidence event. "
            "Differences of nested energies give conservative source intervals."} if outcomes is not None else {}),
        "type_order": list(type_index), "response_bands": bands, "unresolved_states": unresolved,
        "energy_intervals": {key: value.tolist() for key, value in energies.items()},
        "bias_reduced_energies": {key: reduced.get(key) for key in energies},
        "split_designs_used": n_used,
        "supported_orderings": [[j, k] for j in sources for k in sources if energies[j][0] > energies[k][1]],
    }
