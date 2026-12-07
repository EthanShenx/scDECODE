"""Donor-standardized Hellinger comparison of labelled cell populations."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from .biological_bounds import biological_component_bounds
from .biological_sources import BIOLOGICAL_SOURCES
from .correspondence import AnchorGrouping, identity_state_mapping, summarize_mapping_bounds
from .molecular_sampling import molecular_resolution, resampled_moment_contrast_se, transported_moment_contrast
from .population_inference import infer_population
from .shallow import kernels_for, observed_depth_inference, projected_readouts, register_shallow, small_histograms


@dataclass(frozen=True)
class DonorPopulation:
    """Measured joint sublaw per donor and condition, with optional missing mass.

    Missing mass is labelled by its known state and has unknown molecular
    outcome. Measured plus missing mass sums to one over the captured cells.
    Leave missing_mass unset only for a fully measured population by design.
    """

    species: str
    obs: pd.DataFrame
    states: tuple[tuple[str, str], ...]
    joint: np.ndarray
    bookkeeping_states: tuple[tuple[str, str], ...] = ()
    # Optional within-donor resamples in replicate × donor × state × outcome order.
    cell_replicates: np.ndarray | None = None
    missing_mass: np.ndarray | None = None
    cell_missing_replicates: np.ndarray | None = None
    # Depth-N subgroup sublaws measured at min(2,N), included in missing_mass.
    shallow_laws: dict[int, np.ndarray] | None = None
    shallow_replicates: dict[int, np.ndarray] | None = None


def _validate_population(population, covariates):
    obs, states = population.obs, population.states
    joint = np.asarray(population.joint, dtype=float)
    if (joint.ndim != 3 or joint.shape[:2] != (len(obs), len(states)) or not all(joint.shape)
            or not np.isfinite(joint).all() or (joint < 0).any()):
        raise ValueError("Each donor row requires a finite state-by-outcome joint subprobability law")
    missing = np.zeros(joint.shape[:2]) if population.missing_mass is None else np.asarray(population.missing_mass)
    if (missing.shape != joint.shape[:2] or not np.isfinite(missing).all() or (missing < 0).any()
            or not np.allclose((joint.sum(axis=2) + missing).sum(axis=1), 1, atol=1e-10, rtol=0)):
        raise ValueError("Observed joint and missing molecular mass must form one donor probability law")
    if (any(not isinstance(s, tuple) or len(s) != 2 or
            any(not isinstance(x, str) or not x.strip() for x in s) for s in states)
            or len(set(states)) != len(states)):
        raise ValueError("Register unique (type, subtype) pairs in donor population order")
    unused = set(population.bookkeeping_states)
    if not unused.issubset(states) or np.any((joint.sum(axis=2) + missing)[:, [s in unused for s in states]]):
        raise ValueError("Bookkeeping states must be registered, design-empty coordinates")
    fields = ["donor_id", "condition", *covariates]
    if "weight" in covariates or len(set(fields)) != len(fields) or set(fields).difference(obs):
        raise ValueError("Declare distinct donor covariate columns present in both species")
    if obs[fields].isna().any().any() or not obs.condition.isin([0, 1]).all():
        raise ValueError("Donor IDs, binary condition, and target covariates must be complete")
    if obs.duplicated(["donor_id", "condition"]).any():
        raise ValueError("Provide a single joint probability law per donor and condition")
    if population.cell_missing_replicates is not None and (population.cell_replicates is None
                                                          or population.missing_mass is None):
        raise ValueError("Missing-mass resamples require joint resamples and missing_mass")
    if population.cell_replicates is not None:
        cells = np.asarray(population.cell_replicates)
        if cells.ndim != 4 or cells.shape[1:] != joint.shape or len(cells) < 2:
            raise ValueError("Every cell resample must follow the donor and registered state axes")
        if population.cell_missing_replicates is None and missing.any():
            raise ValueError("Resample missing molecular mass along with measured cells")
        unseen = np.zeros(cells.shape[:3]) if population.cell_missing_replicates is None else np.asarray(
            population.cell_missing_replicates)
        if (unseen.shape != cells.shape[:3] or not np.isfinite(unseen).all() or (unseen < 0).any()
                or not np.isfinite(cells).all() or (cells < 0).any()
                or not np.allclose((cells.sum(axis=3) + unseen).sum(axis=2), 1, rtol=0, atol=1e-9)
                or np.any((cells.sum(axis=3) + unseen)[:, :, [s in unused for s in states]])):
            raise ValueError("Every cell resample must give a donor probability law on the registered support")
    return joint


def _check_shallow(population, outcomes):
    if not population.shallow_laws:
        if population.shallow_replicates:
            raise ValueError("Shallow cell resamples need matching shallow depth groups")
        return
    if outcomes is None or population.missing_mass is None:
        raise ValueError("Shallow groups require outcomes and missing_mass")
    depth = int(outcomes[0].sum())
    basis = kernels_for(outcomes)
    total = np.zeros_like(population.missing_mass, dtype=float)
    has_draws = population.cell_replicates is not None
    if has_draws and (population.cell_missing_replicates is None
                      or set(population.shallow_replicates or {}) != set(population.shallow_laws)):
        raise ValueError("Supply all shallow and missing groups in the same cell resamples")
    if not has_draws and population.shallow_replicates:
        raise ValueError("Shallow cell resamples require measured cell resamples")
    draw_total = np.zeros_like(population.cell_missing_replicates, dtype=float) if has_draws else None
    for n, x in population.shallow_laws.items():
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 1 or n >= depth:
            raise ValueError("Shallow library depth must be a positive integer below requested depth")
        if (np.shape(x) != (*total.shape, basis[min(n, 2)].shape[1])
                or not np.isfinite(x).all() or np.any(np.asarray(x) < 0)):
            raise ValueError("Invalid shallow joint subprobability coordinates")
        total += np.sum(x, axis=-1)
        if has_draws:
            y = population.shallow_replicates[n]
            if (np.shape(y) != (len(draw_total), *np.shape(x)) or not np.isfinite(y).all()
                    or np.any(np.asarray(y) < 0)):
                raise ValueError("Invalid shallow molecular resamples")
            draw_total += np.sum(y, axis=-1)
    if np.any(total > np.asarray(population.missing_mass) + 1e-10) or (
            has_draws and np.any(draw_total > np.asarray(population.cell_missing_replicates) + 1e-10)):
        raise ValueError("Shallow subgroups exceed the declared missing molecular mass")


def _standardization(left, right, covariates, target, min_donors):
    if not isinstance(min_donors, Integral) or isinstance(min_donors, bool) or min_donors < 2:
        raise ValueError("min_donors must be an integer of at least two")
    groups = {}
    for side, obs in enumerate((left.obs, right.obs)):
        keys = obs[list(covariates)].itertuples(index=False, name=None) if covariates else [()] * len(obs)
        for row, (key, arm) in enumerate(zip(keys, obs.condition, strict=True)):
            groups.setdefault(key, [[], [], [], []])[2 * side + int(arm)].append(row)
    eligible = {key for key, arms in groups.items() if min(map(len, arms)) >= min_donors}
    if target is None:
        if not eligible:
            raise ValueError("No common covariate stratum meets min_donors in all four arms")
        weights = {key: 1.0 / len(eligible) for key in groups if key in eligible}
    else:
        weights = {}
        for record in target:
            if set(record) != {*covariates, "weight"}:
                raise ValueError("Every target record requires the covariates and a weight")
            key = tuple(record[name] for name in covariates)
            weight = float(record["weight"])
            if key in weights or not np.isfinite(weight) or weight <= 0:
                raise ValueError("Use unique target strata with finite positive weights")
            if key not in eligible:
                raise ValueError(f"Requested target stratum {key!r} lacks common donor support")
            weights[key] = weight
        if not np.isclose(sum(weights.values()), 1.0, rtol=0, atol=1e-10):
            raise ValueError("Target weights must sum to one")
    design = [{**dict(zip(covariates, key)), "donors": list(map(len, arms)),
               "weight": weights.get(key, 0.0),
               "status": ("included" if key in weights else
                          "outside_target" if key in eligible else "insufficient_overlap")}
              for key, arms in groups.items()]
    return weights, groups, design


def _h2(p, q):
    return 0.5 * np.square(np.sqrt(p) - np.sqrt(q)).sum(axis=-1)


def _possible_law_rows(values, observed):
    return [row.tolist() if valid else None for row, valid in zip(values, observed, strict=True)]


def _completion_bounds(u, v, free_u, free_v, *, return_laws=False):
    """Extrema of H²(u + free_u P, v + free_v Q) over free categorical laws."""
    if len(u) == 1:
        if return_laws:
            pair = (np.ones(1), np.ones(1))
            return pair, pair
        return np.zeros(2)
    if not free_u and not free_v:
        if return_laws:
            return (u, v), (u, v)
        return np.repeat(_h2(u, v), 2)
    # Convexity puts a maximum at vertex completions. Distinct chosen atoms
    # contribute separate increments to affinity. The two smallest right-hand
    # increments suffice to minimize over every distinct pair in linear time.
    ru, rv = np.sqrt(u), np.sqrt(v)
    du, dv = np.sqrt(u + free_u) - ru, np.sqrt(v + free_v) - rv
    left, right = du * rv, dv * ru
    best, runner_up = np.argpartition(right, 1)[:2]
    partner = np.full(len(u), best)
    partner[best] = runner_up
    distinct_cost = left + right[partner]
    same_cost = left + right + du * dv
    i, same = distinct_cost.argmin(), same_cost.argmin()
    i, j = (i, partner[i]) if distinct_cost[i] <= same_cost[same] else (same, same)
    arg_u, arg_v = u.copy(), v.copy()
    arg_u[i] += free_u
    arg_v[j] += free_v
    upper = np.clip(_h2(arg_u, arg_v), 0., 1.)

    if np.maximum(u, v).sum() <= 1. + 1e-14:
        # One categorical law can satisfy both lower envelopes simultaneously.
        if return_laws:
            common = np.maximum(u, v)
            common[np.argmax(common)] += 1 - common.sum()
            return (common, common), (arg_u, arg_v)
        return np.array([0., upper])
    # For incompatible floors each optimal law raises its small coordinates
    # in proportion to the opposite floor. The two scaling factors are <= 1,
    # so a coordinate is never raised on both sides. These laws satisfy the
    # first-order conditions for maximizing the jointly concave affinity.
    def complete(floor, opposite, free):
        if not free:
            return floor
        lo, hi = 0., 1.
        for _ in range(54):
            mid = (lo + hi) / 2
            if np.maximum(floor, mid * opposite).sum() > 1:
                hi = mid
            else:
                lo = mid
        return np.maximum(floor, (lo + hi) / 2 * opposite)
    min_u, min_v = complete(u, v, free_u), complete(v, u, free_v)
    if return_laws:
        return (min_u, min_v), (arg_u, arg_v)
    lower = _h2(min_u, min_v)
    return np.array([min(lower, upper), upper])


def _available_arrays(values):
    return {key: np.where(np.isfinite(value), value, None).tolist() for key, value in values.items()}


def _compare_stratum(joint, types, outcomes, *, details=True, resample_moments=False, missing_mass=None, shallow=None):
    p = joint.sum(axis=2)
    missing = np.zeros_like(p) if missing_mass is None else missing_mass
    p = p + missing
    f = np.divide(joint, p[:, :, None], out=np.zeros_like(joint), where=p[:, :, None] > 0)
    a, b = (p[1] + p[2]) / 2, (p[3] + p[0]) / 2
    fa, fb = (f[1] + f[2]) / 2, (f[3] + f[0]) / 2
    free = np.divide(missing, p, out=np.ones_like(p), where=p > 0)
    free_a, free_b = (free[1] + free[2]) / 2, (free[3] + free[0]) / 2
    known = (free_a == 0) & (free_b == 0)
    geometric = np.sqrt(a * b)
    weighted = np.zeros_like(a)
    weighted[known] = geometric[known] * _h2(fa[known], fb[known])
    state_bounds = np.repeat(weighted[:, None], 2, axis=1)
    partial = np.flatnonzero(~known & (geometric > 0))
    for j in partial:
        state_bounds[j] = geometric[j] * _completion_bounds(fa[j], fb[j], free_a[j], free_b[j])
    molecular = state_bounds.sum(axis=0)
    occupancy = float(_h2(a, b))
    within_type = 0.0
    type_energy = 0.0
    by_type = {}
    for kind in dict.fromkeys(types):
        idx = np.array([t == kind for t in types])
        pa, pb = a[idx].sum(), b[idx].sum()
        top = float(0.5 * (np.sqrt(pa) - np.sqrt(pb)) ** 2)
        sub = float(np.sqrt(pa * pb) * _h2(a[idx] / pa, b[idx] / pb)) if min(pa, pb) > 0 else 0.0
        type_energy += top
        within_type += sub
        if details:
            by_type[kind] = {"type": top, "within_type": sub, "known_molecular": float(weighted[idx].sum()),
                             "molecular_bounds": state_bounds[idx].sum(axis=0).tolist()}
    bounds = {key: (value, value) for key, value in
              (("type", type_energy), ("within_type", within_type), ("occupancy", occupancy))}
    bounds["molecular"] = tuple(molecular)
    bounds["total"] = tuple(np.minimum(1., occupancy + molecular))
    if outcomes is not None:
        components = {"molecular_mean": "one_transcript", "molecular_second_order": "second_transcript",
                      "molecular_higher_order": "higher_order"}
        resolution = molecular_resolution(fa, fb, outcomes)
        depth = int(np.sum(outcomes[0]))
        for name, field in components.items():
            bounds[name] = np.full(2, geometric[known] @ resolution[field][known])
        if len(partial):
            from .molecular_sampling import thinning_kernel
            kernels = [thinning_kernel(outcomes, d) if d < depth else None for d in (1, 2)]
            for j in partial:
                full = state_bounds[j]
                cumulative = [np.zeros(2)]
                for kernel in kernels:
                    # A thinned free law satisfies its thinned lower envelope.
                    # Allowing every completion on that alphabet is conservative.
                    interval = (full if kernel is None else geometric[j] * _completion_bounds(
                        fa[j] @ kernel, fb[j] @ kernel, free_a[j], free_b[j]))
                    cumulative.append(np.minimum(interval, full[1]))
                cumulative.append(full)
                for order, name in enumerate(components, start=1):
                    if order > depth:
                        continue
                    coarse, fine = cumulative[order - 1], cumulative[order]
                    bounds[name] += np.maximum([fine[0] - coarse[1], fine[1] - coarse[0]], 0.)
        bounds.update({name: tuple(bounds[name]) for name in components})
    projections = {}
    if shallow is not None:
        projections = projected_readouts(joint, missing, p, outcomes, shallow)
        full = projections[depth]["bounds"] * geometric[:, None]
        state_bounds = np.column_stack((np.maximum(full[:, 0], state_bounds[:, 0]),
                                        np.minimum(full[:, 1], state_bounds[:, 1])))
        state_bounds[:, 1] = np.maximum(state_bounds[:, 0], state_bounds[:, 1])
        mol = state_bounds.sum(axis=0)
        bounds["molecular"] = tuple(mol)
        bounds["total"] = tuple(np.minimum(1., occupancy + mol))
        last = np.zeros_like(state_bounds)
        for k, name in ((1, "molecular_mean"), (2, "molecular_second_order"), (depth, "molecular_higher_order")):
            if (k == 2 and depth < 2) or (name == "molecular_higher_order" and depth < 3):
                continue
            new = state_bounds if k == depth else projections[k]["bounds"] * geometric[:, None]
            difference = np.maximum(0., new - last[:, ::-1]).sum(axis=0)
            old = bounds[name]
            lo, hi = max(difference[0], old[0]), min(difference[1], old[1])
            bounds[name] = (lo, max(lo, hi))
            last = new
        if details:
            for kind, data in by_type.items():
                selected = np.array([t == kind for t in types])
                data["molecular_bounds"] = state_bounds[selected].sum(axis=0).tolist()
    biological = {}
    if outcomes is not None:
        mean_boxes = None
        if projections:
            full = projections[depth]
            floors, ceilings = full["lower"], full["upper"]
            left_lo, right_lo = (floors[1]+floors[2])/2, (floors[3]+floors[0])/2
            left_hi, right_hi = (ceilings[1]+ceilings[2])/2, (ceilings[3]+ceilings[0])/2
            first = projections[1]
            low, high = first["lower"], first["upper"]
            mean_boxes = ((low[1]+low[2])/2, (high[1]+high[2])/2,
                          (low[3]+low[0])/2, (high[3]+high[0])/2)
        else:
            left_lo, right_lo = fa, fb
            left_hi, right_hi = fa + free_a[:, None], fb + free_b[:, None]
        unweighted = np.divide(state_bounds, geometric[:, None],
                               out=np.zeros_like(state_bounds), where=geometric[:, None] > 0)
        conditional_bounds = biological_component_bounds(
            left_lo, left_hi, right_lo, right_hi, outcomes, unweighted, mean_boxes)
        biological = {key: limits * geometric[:, None] for key, limits in conditional_bounds.items()}
        bounds.update({key: limits.sum(axis=0) for key, limits in biological.items()})
        for kind, data in by_type.items():
            subset = np.asarray(types) == kind
            data["biological_bounds"] = {key: limits[subset].sum(axis=0).tolist()
                                         for key, limits in biological.items()}
    moments = None
    if outcomes is not None and (details or resample_moments):
        moments = transported_moment_contrast(np.where(free_a[:, None] == 0, fa, np.nan),
                                              np.where(free_b[:, None] == 0, fb, np.nan), outcomes)
        if projections:
            # Use an identified marginal even if more than one deep law fits.
            for k, view in projections.items():
                labels = outcomes if k == depth else small_histograms(outcomes.shape[1], k)
                observed = transported_moment_contrast(view["left"], view["right"], labels)
                for side, values in observed.items():
                    for field, value in values.items():
                        if field == "sampling_variance":
                            value = value * (k / depth)
                        moments[side][field] = np.where(np.isfinite(value), value, moments[side][field])
    if not details:
        if resample_moments:
            return bounds, moments["left_minus_right"]
        return bounds
    direct_shallow = {}
    if projections:
        # Keep measurements at their attainable depths even if their plug-in
        # pair frequencies admit no extension to a deeper exchangeable law.
        basis = kernels_for(outcomes)
        for k, measured in shallow["observed"].items():
            thin = (joint.reshape(-1, joint.shape[-1]) @ basis[k]).reshape(*joint.shape[:2], -1)
            left_over = np.maximum(missing - measured.sum(axis=-1), 0.)
            direct_shallow[str(k)] = _compare_stratum(thin + measured, types, None,
                                                    missing_mass=left_over, details=False)["molecular"]
        f = projections[depth]["lower"]
        free = np.maximum(1. - f.sum(axis=-1), 0.)
        fixed = np.isclose(f, projections[depth]["upper"], rtol=0, atol=2e-12).all(axis=-1)
        free[fixed] = 0.
        fa, fb = (f[1] + f[2])/2, (f[3] + f[0])/2
        free_a, free_b = (free[1]+free[2])/2, (free[3]+free[0])/2
        unresolved = np.abs(state_bounds[:, 1] - state_bounds[:, 0]) > 2e-12
        partial = np.flatnonzero(unresolved & (geometric > 0))
        for kind, data in by_type.items():
            data["known_molecular"] = float(state_bounds[(np.array(types) == kind) & ~unresolved, 0].sum())
    partial_total = state_bounds[partial].sum(axis=0)
    responses = []
    for control, case in ((0, 1), (2, 3)):
        responses.append({"state_mass": p[case] - p[control],
                          "conditional": _possible_law_rows(f[case] - f[control],
                                                            (free[case] == 0) & (free[control] == 0))})
    return {"bounds": bounds, "arm_state_mass": p, "transported_mass": [a, b],
            "biological_bounds_by_state": {key: limits.tolist() for key, limits in biological.items()},
            "shallow_depth_groups": [] if shallow is None else shallow["records"],
            "observed_depth_molecular_bounds": direct_shallow,
            "shallow_model_status": ("first_moment_relaxation" if shallow is not None and
                                     shallow["relaxed"] else
                                     "compatible" if shallow is not None else "no_shallow_groups"),
            "depth_cumulative_bounds_by_state": {str(k): (v["bounds"]*geometric[:, None]).tolist()
                                                 for k, v in projections.items()},
            "arm_missing_molecular_mass": missing, "arm_conditional_free_fraction": free,
            "arm_conditional_floor": f, "transported_conditional_floor": [fa, fb],
            "transported_conditional_free_fraction": [free_a, free_b],
            "arm_conditional": [_possible_law_rows(row, gap == 0) for row, gap in zip(f, free)],
            "species_response": responses,
            "transported_moments": {k: _available_arrays(v) for k, v in moments.items()} if moments else None,
            "transported_conditional": [_possible_law_rows(fa, free_a == 0), _possible_law_rows(fb, free_b == 0)],
            "molecular_by_state": [float(lo) if lo == hi else None for lo, hi in state_bounds],
            "molecular_bounds_by_state": state_bounds.tolist(),
            "unresolved_molecular_lower": float(partial_total[0]), "unresolved_molecular_upper": float(partial_total[1]),
            "by_type": by_type}


def _envelope(bounds):
    return {name: [min(item[name][0] for item in bounds), max(item[name][1] for item in bounds)]
            for name in bounds[0]}


def _source_difference(bounds, first, second):
    return (bounds[first][0] - bounds[second][1], bounds[first][1] - bounds[second][0])


def _cell_precision(left, right, kernels, types, outcomes, weights, groups, details):
    replicates = (left.cell_replicates, right.cell_replicates)
    if all(x is None for x in replicates):
        return None
    if any(x is None for x in replicates):
        raise ValueError("Both populations must provide within-donor cell resamples")
    n = len(replicates[0])
    if n < 2 or any(x.shape != (n, *pop.joint.shape) for x, pop in zip(replicates, (left, right))):
        raise ValueError("Cell resamples require matching draws on the original donor axes")
    totals, by_stratum = {}, []
    for (key, weight), point in zip(weights.items(), details, strict=True):
        contrasts = []
        relaxed_draws = 0
        means = [kernels[i // 2].T @ replicates[i // 2][:, rows].mean(axis=1)
                 for i, rows in enumerate(groups[key])]
        missing_means = []
        for i, rows in enumerate(groups[key]):
            species = i // 2
            source = (left, right)[species].cell_missing_replicates
            observed = np.zeros(means[i].shape[:2]) if source is None else (
                source[:, rows].mean(axis=1) @ kernels[species])
            missing_means.append(observed)
        for draw, joint in enumerate(zip(*means, strict=True)):
            missing = np.stack([mass[draw] for mass in missing_means])
            shallow = register_shallow((left, right), kernels, groups[key], outcomes, draw=draw)
            relaxed_draws += int(shallow is not None and shallow["relaxed"])
            if outcomes is None:
                bounds = _compare_stratum(np.stack(joint), types, outcomes, details=False, missing_mass=missing, shallow=shallow)
            else:
                bounds, contrast = _compare_stratum(np.stack(joint), types, outcomes, details=False,
                                                    resample_moments=True, missing_mass=missing, shallow=shallow)
                contrasts.append(contrast)
            for name, limits in bounds.items():
                if name not in totals:
                    totals[name] = np.zeros((n, 2))
                totals[name][draw] += weight * np.asarray(limits)
        if contrasts:
            precision = resampled_moment_contrast_se(contrasts, point["transported_moments"]["left_minus_right"])
            by_stratum.append({"covariate_levels": list(key), "shallow_pair_relaxation_draws": relaxed_draws,
                               "contrast_se": _available_arrays(precision["contrast_se"]),
                               "valid_draws": {k: v.tolist() for k, v in precision["valid_draws"].items()}})
    return {"draws": n, "endpoint_se": {k: v.std(axis=0, ddof=1) for k, v in totals.items()}, "strata": by_stratum}


def compare_donor_populations(left, right, *, covariates=(), target=None, mappings=None,
                              outcomes=None, min_donors=2, confidence=0.95, split_repeats=16, seed=0,
                              resolution_options=None):
    """Compare two species using joint probabilities in donor × native state × outcome order.

    Both populations must use the same molecular outcome axis. Supply fixed-depth
    transcript histograms in that order to resolve the molecular energy by depth.
    Each target record contains the common covariate levels and a positive weight.
    The default gives equal weight to each stratum supported in all four arms.
    The decomposition reports contributions and shares of total squared Hellinger
    discrepancy at the declared resolution. Set confidence=None for a descriptive fit.
    """
    if left.species == right.species or any(not isinstance(p.species, str) or not p.species.strip()
                                            for p in (left, right)):
        raise ValueError("Supply two distinct species")
    if isinstance(covariates, str):
        raise ValueError("covariates must be a sequence of column names")
    covariates = tuple(covariates)
    jl, jr = [_validate_population(pop, covariates) for pop in (left, right)]
    if jl.shape[2] != jr.shape[2]:
        raise ValueError("Both species must share a molecular outcome axis")
    if outcomes is not None:
        outcomes = np.asarray(outcomes)
        if outcomes.ndim != 2 or outcomes.shape[0] != jl.shape[2]:
            raise ValueError("Outcomes must specify one transcript histogram per molecular bin")
    for population in (left, right):
        _check_shallow(population, outcomes)
    weights, groups, design = _standardization(left, right, covariates, target, min_donors)
    if mappings is None:
        mappings = [identity_state_mapping(left.states, right.states)]
    mappings = tuple(mappings)
    if not mappings or len(set(m.name for m in mappings)) != len(mappings):
        raise ValueError("Provide a nonempty set of mappings with unique names")
    if resolution_options is not None and not any(isinstance(m, AnchorGrouping) for m in mappings):
        raise ValueError("resolution_options apply to an anchor grouping with finer assignments")
    native_types = {"left_types": tuple(t for t, _ in left.states), "right_types": tuple(t for t, _ in right.states)}
    reports, decision_inputs = {}, {}
    for mapping in mappings:
        al, ar, types = mapping.align(jl, jr, **native_types)
        by_arm = (al, al, ar, ar)
        strata = [tuple(x[rows] for x, rows in zip(by_arm, groups[key], strict=True)) for key in weights]
        kl, kr, _ = mapping.expanded_kernels(**native_types)
        missing_strata = None
        if left.missing_mass is not None or right.missing_mass is not None:
            aligned_missing = [np.zeros((len(pop.obs), kernel.shape[1])) if pop.missing_mass is None else
                               np.asarray(pop.missing_mass) @ kernel
                               for pop, kernel in ((left, kl), (right, kr))]
            missing_strata = [tuple(aligned_missing[i // 2][rows] for i, rows in enumerate(groups[key]))
                              for key in weights]
        ids = [tuple(pop.obs.donor_id.to_numpy()[rows] for pop, rows in
                     zip((left, left, right, right), groups[key], strict=True)) for key in weights]
        shallow_strata = [register_shallow((left, right), (kl, kr), groups[key], outcomes) for key in weights]
        details = [_compare_stratum(np.stack([arm.mean(axis=0) for arm in arms]), types, outcomes,
                                    missing_mass=None if missing_strata is None else
                                    np.stack([m.mean(axis=0) for m in missing_strata[k]]), shallow=shallow_strata[k])
                   for k, arms in enumerate(strata)]
        aggregate = {k: np.average([s["bounds"][k] for s in details], axis=0, weights=list(weights.values()))
                     for k in details[0]["bounds"]}
        sides = tuple(mapping.column_sides)
        inference = None
        if confidence is not None:
            masks = [(kernel[[s not in pop.bookkeeping_states for s in pop.states]].sum(axis=0) == 0)
                     for kernel, pop in ((kl, left), (kr, right))]
            structural = np.stack([masks[0], masks[0], masks[1], masks[1]])
            decision_inputs[mapping.name] = (strata, structural, missing_strata)
            inference = infer_population(strata, types, list(weights.values()), confidence=confidence,
                                         n_mappings=len(mappings), structural_zeros=structural, donor_ids=ids,
                                         split_repeats=split_repeats, seed=seed, outcomes=outcomes, missing_mass=missing_strata)
        if inference is not None and any(view is not None for view in shallow_strata):
            inference["observed_shallow_depths"] = observed_depth_inference(
                (left, right), (kl, kr), groups, weights, outcomes, types, structural, ids,
                confidence=confidence, n_mappings=len(mappings),
                empirical_pairs_feasible=not any(s is not None and s["relaxed"] for s in shallow_strata))
            implied = inference["observed_shallow_depths"]["implied_deep_contrast"]
            implied["mapping"] = mapping.name
            implied["resolution"] = "anchor_common_group" if isinstance(mapping, AnchorGrouping) else "registered_mapping"
        private = np.asarray(sides) != "shared"
        for k, (key, detail, arms) in enumerate(zip(weights, details, strata, strict=True)):
            detail["covariates"] = dict(zip(covariates, key))
            detail["weight"] = weights[key]
            detail["unmatched_arm_mass"] = detail["arm_state_mass"][:, private].sum(axis=1)
            detail["donors_with_measured_state"] = [np.count_nonzero(arm.sum(axis=2), axis=0) for arm in arms]
            detail["donors_with_state"] = [np.count_nonzero(arm.sum(axis=2) + (
                0 if missing_strata is None else missing_strata[k][i]), axis=0) for i, arm in enumerate(arms)]
        labels = []
        for column, (kind, side) in enumerate(zip(types, sides, strict=True)):
            label = {"type": kind, "side": side}
            for key, pop, kernel in (("left", left, kl), ("right", right, kr)):
                label[key] = [{"native_state": pop.states[i], "fraction": float(kernel[i, column])}
                              for i in np.flatnonzero(kernel[:, column])]
            labels.append(label)
        reports[mapping.name] = {"left_kernel": mapping.left, "right_kernel": mapping.right,
                                 "types": types, "column_sides": sides, "aligned_states": labels, "strata": details,
                                 "bounds": aggregate, "inference": inference,
                                 "conditional_cell_precision": _cell_precision(
                                     left, right, (kl, kr), types, outcomes, weights, groups, details)}
    summary = summarize_mapping_bounds({name: report["bounds"] for name, report in reports.items()})
    gaps = {name: {"gap": _source_difference(report["bounds"], "occupancy", "molecular")}
            for name, report in reports.items()}
    gap_bounds = summarize_mapping_bounds(gaps)["gap"]
    result = {"method": "labelled_population_hellinger", "arm_order": [[s, c] for s in (left.species, right.species)
                                                                       for c in (0, 1)],
              "covariates": covariates, "design": design, "native_states": [left.states, right.states],
              "mapping_bounds": {k: [v["lower"], v["upper"]] for k, v in summary.items()},
              "occupancy_minus_molecular": {"mapping_bounds": [gap_bounds["lower"], gap_bounds["upper"]],
                                           "lower_mappings": gap_bounds["lower_mappings"],
                                           "upper_mappings": gap_bounds["upper_mappings"]},
              "mapping_witnesses": {k: {"lower": v["lower_mappings"], "upper": v["upper_mappings"]}
                                    for k, v in summary.items()}, "mappings": reports}
    if confidence is not None:
        intervals = [r["inference"]["energy_intervals"] for r in reports.values()]
        result["simultaneous_intervals"] = _envelope(intervals)
        gap_intervals = [_source_difference(b, "occupancy", "molecular") for b in intervals]
        result["occupancy_minus_molecular"]["simultaneous_interval"] = [
            min(lo for lo, _ in gap_intervals), max(hi for _, hi in gap_intervals)]
        families = [("occupancy", "molecular"), ("type", "within_type", "molecular")]
        if outcomes is not None:
            families.append(("type", "within_type", "molecular_mean", "molecular_second_order",
                             "molecular_higher_order"))
            families.append(("type", "within_type", *BIOLOGICAL_SOURCES))
        pairs = dict.fromkeys((a, b) for family in families for a in family for b in family if a != b)
        result["supported_orderings"] = [(a, b) for a, b in pairs if all(v[a][0] > v[b][1] for v in intervals)]
        from .population_decision import direct_population_inference
        finite = {name: report["inference"]["energy_intervals"] for name, report in reports.items()}
        direct = direct_population_inference(decision_inputs, ids, list(weights.values()), finite, confidence, seed)
        from .donor_sensitivity import rare_donor_guard
        kernels = {m.name: m.expanded_kernels(**native_types)[:2] for m in mappings}
        rare_donor_guard(direct, (left, right), groups, weights, kernels, finite,
                         refinement_maps=[m.name for m in mappings if isinstance(m, AnchorGrouping)])
        result["direct_inference"] = direct
        gap = result["occupancy_minus_molecular"]
        gap["finite_sample_interval"] = gap["simultaneous_interval"]
        gap["direct_interval"] = direct["intervals"]["occupancy_minus_molecular"]
    statuses = {s["shallow_model_status"] for r in reports.values() for s in r["strata"]}
    if statuses != {"no_shallow_groups"}:
        relaxed = "first_moment_relaxation" in statuses
        result["shallow_depth_model"] = {
            "status": "first_moment_relaxation" if relaxed else "compatible",
            "empirical_pair_constraints_feasible": not relaxed,
            "assumption": "Within each arm, donor stratum, native state and library depth, the measured "
                          "one- or two-transcript law is a random thinning of a common-depth count law.",
            "bounds_scope": "Conservative coordinate projections of feasible extensions. For an incompatible "
                            "empirical pair law, the deep comparison uses its one-transcript constraint only. "
                            "Each original measured marginal is reported separately.",
            "uncertainty_scope": "Cell resamples refit the constraints. The separate lower-depth donor family "
                                 "also implies a deep molecular lower bound and source contrast under exchangeable "
                                 "thinning. The unrestricted deep donor and source-decision safeguards retain "
                                 "their original coverage family.",
        }
    groupings = [mapping for mapping in mappings if isinstance(mapping, AnchorGrouping)]
    if groupings:
        from .population_resolution import resolution_report
        result["resolution_analysis"] = {
            m.name: resolution_report(m, (left, right), groups, weights, reports[m.name],
                                      direct=result.get("direct_inference"), outcomes=outcomes,
                                      options=resolution_options) for m in groupings
        }
        result["mapping_bounds_resolution"] = "supplied mappings; automatic anchors use the finest common grouping"
        from .refinement_decision import refinement_decision
        result["refinement_decision"] = refinement_decision(result, tuple(weights.values()), jl.shape[2] == 1)
        if "direct_inference" in result:
            result["direct_inference"]["rare_donor_sensitivity"].pop("component_enclosures_by_mapping", None)
    if outcomes is not None:
        result["depth"] = int(outcomes[0].sum())
        result["n_scored_genes"] = outcomes.shape[1] - 1
    from .population_decomposition import build_population_decomposition
    return {"method": result["method"], "decomposition": build_population_decomposition(result), **result}
