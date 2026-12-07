"""Finite-exchangeable extensions of observed short-library count laws.

Constraints are formed within native state, arm, covariate stratum, and
observed library depth, after equal-donor averaging of the subprobabilities.
"""
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
from scipy import sparse
from scipy.linalg import qr
from scipy.optimize import linprog

from .molecular_sampling import thinning_kernel


def small_histograms(categories, order):
    """Small-k histograms in the column order of thinning_kernel."""
    if order == 1:
        return np.eye(categories, dtype=int)
    i, j = np.triu_indices(categories)
    return np.eye(categories, dtype=int)[i] + np.eye(categories, dtype=int)[j]


def shallow_cell_laws(law):
    """Yield actual N, cell rows and the observed min(N,2)-transcript law."""
    for n in np.unique(law.library_sizes[~law.eligible]):
        if n < 1:
            continue
        rows = np.flatnonzero(law.library_sizes == n)
        count = law.category_counts[rows].astype(float)
        if n == 1:
            probabilities = count
        else:
            i, j = np.triu_indices(count.shape[1])
            probabilities = count[:, i] * (count[:, j] - (i == j)) * np.where(i == j, 1., 2.) / (n * (n-1.))
        yield int(n), rows, probabilities


@lru_cache(maxsize=8)
def _kernels(shape, raw):
    outcomes = np.frombuffer(raw, dtype=np.int64).reshape(shape)
    d = int(outcomes[0].sum())
    return {k: thinning_kernel(outcomes, k) for k in (1, 2) if k < d} | {d: sparse.eye(len(outcomes), format="csr")}


def kernels_for(outcomes):
    axis = np.ascontiguousarray(outcomes, dtype=np.int64)
    return _kernels(axis.shape, axis.tobytes())


def _solve_extension(q, basis, order):
    observed = basis[order]
    # A positive deep atom must be silent in every unobserved shallow bin.
    possible = np.flatnonzero(np.asarray(observed[:, q == 0].sum(axis=1)).ravel() == 0)
    if not possible.size:
        return None
    rows = np.flatnonzero(q > 0)
    equality = observed[possible][:, rows].T.tocsr()
    rhs = q[rows]
    # Enumerate every basic feasible solution when the alphabet is small.
    # This provides exact coordinate extrema in all projected readouts.
    vertices = None
    if len(possible) <= 20 and len(rows) <= 40:
        a = equality.toarray()
        rank = np.linalg.matrix_rank(a)
        if comb(len(possible), rank) <= 256:
            _, _, pivot = qr(a.T, pivoting=True, mode="economic")
            independent = pivot[:rank]
            found = []
            for cols in combinations(range(len(possible)), rank):
                block = a[independent][:, cols]
                if np.linalg.matrix_rank(block) != rank:
                    continue
                coeff = np.linalg.solve(block, rhs[independent])
                if coeff.min() < -1e-11:
                    continue
                x = np.zeros(len(possible))
                x[list(cols)] = np.maximum(coeff, 0.)
                if np.max(np.abs(a @ x - rhs)) <= 1e-10:
                    found.append(x)
            if not found:
                return None
            vertices = np.array(found)
    if vertices is None:
        # Any additional feasible directions remain in the outer envelope;
        # the LP checks the full equality constraints without an outcome cap.
        fit = linprog(np.zeros(len(possible)), A_eq=equality, b_eq=rhs, method="highs",
                      options={"primal_feasibility_tolerance": 1e-9})
        if fit.status == 2:
            return None
        if not fit.success or np.max(np.abs(equality @ fit.x - rhs)) > 1e-8:
            raise RuntimeError("Could not verify the shallow-readout extension numerically.")
        x = fit.x
    else:
        x = vertices[0]
    deep_witness = np.zeros(observed.shape[0])
    deep_witness[possible] = x
    low, high = {}, {}
    for level, kernel in basis.items():
        if vertices is not None:
            projected = vertices @ kernel[possible]
            low[level], high[level] = projected.min(axis=0), projected.max(axis=0)
        else:
            subset = kernel[possible]
            low[level] = subset.min(axis=0).toarray().ravel()
            high[level] = subset.max(axis=0).toarray().ravel()
    low[order] = high[order] = q
    if order == 2:
        categories = basis[1].shape[1]
        low[1] = high[1] = q @ (small_histograms(categories, 2) / 2)
    return deep_witness, low, high


def depth_completion(q, outcomes, measured_depth):
    """Return a deep witness, attainable shallow constraints and coordinate envelopes.

    q is an unnormalized shallow group sublaw, in thinning-kernel column
    order. A nonextendible empirical pair law is flagged explicitly. Its
    fallback reproduces only its observed one-transcript law and is labelled
    as a relaxation. The empirical pair law remains available to callers.
    """
    basis = kernels_for(outcomes)
    d = max(basis)
    if measured_depth not in (1, 2) or measured_depth >= d:
        raise ValueError("Supply a positive measured depth below the requested readout.")
    q = np.asarray(q, dtype=float)
    if q.shape != (basis[measured_depth].shape[1],) or np.any(q < 0) or not np.isfinite(q).all():
        raise ValueError("Shallow joint mass must match the measured thinning alphabet.")
    mass = q.sum()
    if mass == 0:
        zeros = {k: np.zeros(t.shape[1]) for k, t in basis.items()}
        return {"status": "exact", "witness": np.zeros(len(outcomes)), "lower": zeros, "upper": zeros}
    target = q / mass
    solved = _solve_extension(target, basis, measured_depth)
    status = "exact"
    if solved is None and measured_depth == 2:
        status = "first_moment_relaxation"
        target = target @ (small_histograms(basis[1].shape[1], 2) / 2)
        solved = _solve_extension(target, basis, 1)
    if solved is None:
        raise ValueError("The supplied histogram alphabet has no extension for the measured one-transcript law.")
    witness, low, high = solved
    return {"status": status, "witness": witness * mass,
            "lower": {k: v * mass for k, v in low.items()}, "upper": {k: v * mass for k, v in high.items()}}


def register_shallow(populations, kernels, groups, outcomes, *, draw=None):
    """Register native group constraints after averaging donor subprobabilities within an arm."""
    if outcomes is None or not any(p.shallow_laws for p in populations):
        return None
    basis = kernels_for(outcomes)
    cols = kernels[0].shape[1]
    floors = {k: np.zeros((4, cols, v.shape[1])) for k, v in basis.items()}
    ceilings = {k: np.zeros_like(v) for k, v in floors.items()}
    covered = np.zeros((4, cols))
    measured = {k: np.zeros_like(v) for k, v in floors.items() if k < max(basis)}
    records = []
    relaxed = False
    for arm, rows in enumerate(groups):
        side = arm // 2
        pop, registration = populations[side], kernels[side]
        data = pop.shallow_laws if draw is None else pop.shallow_replicates
        for n, samples in (data or {}).items():
            samples = np.asarray(samples)
            native = (samples[rows] if draw is None else samples[draw, rows]).mean(axis=0)
            for s in np.flatnonzero(native.sum(axis=1)):
                q, scale = native[s], registration[s]
                ext = depth_completion(q, outcomes, min(n, 2))
                relaxed |= ext["status"] != "exact"
                covered[arm] += q.sum() * scale
                for k in basis:
                    floors[k][arm] += scale[:, None] * ext["lower"][k]
                    ceilings[k][arm] += scale[:, None] * ext["upper"][k]
                order = min(n, 2)
                one = q if order == 1 else q @ (small_histograms(basis[1].shape[1], 2) / 2)
                measured[1][arm] += scale[:, None] * one
                if order == 2:
                    measured[2][arm] += scale[:, None] * q
                if draw is None:
                    records.append({"arm": arm, "native_state": pop.states[s], "library_depth": n,
                                    "measured_depth": order, "observed_subprobability": q.tolist(),
                                    "one_transcript_subprobability": one.tolist(), "status": ext["status"],
                                    "deep_witness": ext["witness"].tolist()})
    if not np.any(covered):
        return None
    return {"covered": covered, "lower": floors, "upper": ceilings, "observed": measured,
            "records": records, "relaxed": relaxed}


def _hellinger_boxes(lo, hi, other_lo, other_hi):
    """Enclose distances between normalized laws in the coordinate projections."""
    a, b, c, d = [np.sqrt(np.clip(v, 0., 1.)) for v in (lo, hi, other_lo, other_hi)]
    lower = np.maximum(1 - (b*d).sum(axis=-1), .5 * np.square(np.maximum.reduce(
        [np.zeros_like(a), a-d, c-b])).sum(axis=-1))
    upper = np.minimum(1 - (a*c).sum(axis=-1), .5*np.maximum((b-c)**2, (d-a)**2).sum(axis=-1))
    return np.column_stack((np.clip(lower, 0., 1.), np.clip(np.maximum(lower, upper), 0., 1.)))


def projected_readouts(joint, missing, p, outcomes, registered):
    """Push each feasible group into the same depth-d laws and subsequent thinnings.

    Coordinatewise envelopes give conservative Hellinger bounds. Identified
    projections are retained exactly, including lower-depth laws when several
    deep extensions exist. All true extensions obey cumulative data processing.
    """
    levels = {}
    free = np.maximum(missing - registered["covered"], 0.)
    for k, kernel in kernels_for(outcomes).items():
        observed = (joint.reshape(-1, joint.shape[-1]) @ kernel).reshape(*joint.shape[:2], -1)
        lower = observed + registered["lower"][k]
        upper = observed + registered["upper"][k] + free[:, :, None]
        denominator = p[:, :, None]
        low = np.divide(lower, denominator, out=np.zeros_like(lower), where=denominator > 0)
        high = np.divide(upper, denominator, out=np.ones_like(upper), where=denominator > 0)
        lo_a, lo_b = (low[1]+low[2])/2, (low[3]+low[0])/2
        hi_a, hi_b = (high[1]+high[2])/2, (high[3]+high[0])/2
        bounds = _hellinger_boxes(lo_a, hi_a, lo_b, hi_b)
        fixed_a = np.isclose(lo_a, hi_a, rtol=0, atol=2e-12).all(axis=-1)
        fixed_b = np.isclose(lo_b, hi_b, rtol=0, atol=2e-12).all(axis=-1)
        both = fixed_a & fixed_b
        bounds[both] = (.5 * np.square(np.sqrt(lo_a[both])-np.sqrt(lo_b[both])).sum(axis=-1))[:, None]
        levels[k] = {"bounds": bounds, "left": np.where(fixed_a[:, None], lo_a, np.nan),
                     "right": np.where(fixed_b[:, None], lo_b, np.nan), "lower": low, "upper": high}
    ordered = sorted(levels)
    for left, right in zip(ordered, ordered[1:]):
        levels[right]["bounds"][:, 0] = np.maximum(levels[right]["bounds"][:, 0], levels[left]["bounds"][:, 0])
    for right, left in zip(ordered[:0:-1], ordered[-2::-1]):
        levels[left]["bounds"][:, 1] = np.minimum(levels[left]["bounds"][:, 1], levels[right]["bounds"][:, 1])
    return levels

def observed_depth_inference(populations, registration, groups, weights, outcomes, types,
                             structural, ids, *, confidence, n_mappings, empirical_pairs_feasible):
    """Separate simultaneous finite-sample bands for the observable cumulative depths.

    These bands cover registered depth marginals across the planned lower
    depths and candidate mappings. They do not impose an empirical pair law
    as an exact restriction on donor population means.
    """
    from .population_inference import infer_population
    basis = kernels_for(outcomes)
    lower_levels = [k for k in basis if k < max(basis)]
    report, occupancy = {}, {}
    for k in lower_levels:
        source_laws, unknown = [], []
        for pop, kernel in zip(populations, registration):
            joint = np.asarray(pop.joint)
            observed = (joint.reshape(-1, joint.shape[-1]) @ basis[k]).reshape(*joint.shape[:2], -1)
            missing = np.zeros(joint.shape[:2]) if pop.missing_mass is None else np.array(pop.missing_mass, copy=True)
            for n, sublaw in (pop.shallow_laws or {}).items():
                order = min(n, 2)
                if order >= k:
                    q = np.asarray(sublaw)
                    measured = q if k == order else q @ (small_histograms(outcomes.shape[1], 2) / 2)
                    observed += measured
                    missing -= measured.sum(axis=-1)
            source_laws.append(kernel.T @ observed)
            unknown.append(np.maximum(missing, 0.) @ kernel)
        arms = [tuple(source_laws[i // 2][rows] for i, rows in enumerate(groups[key])) for key in weights]
        absent = [tuple(unknown[i // 2][rows] for i, rows in enumerate(groups[key])) for key in weights]
        bands = infer_population(arms, types, list(weights.values()), confidence=confidence, structural_zeros=structural,
                                 donor_ids=ids, n_mappings=n_mappings * len(lower_levels), split_repeats=0,
                                 missing_mass=absent)
        report[str(k)] = bands["energy_intervals"]["molecular"]
        occupancy[str(k)] = bands["energy_intervals"]["occupancy"]
    # On one simultaneous coverage event O is shared by every depth and
    # M_k <= M_d <= 1-O. Dropping the pair restriction after a failed
    # compatibility check is covered by the same planned family event.
    used = lower_levels if empirical_pairs_feasible else [1]
    occupancy_lo = max(occupancy[str(k)][0] for k in used)
    molecular_lo = max(report[str(k)][0] for k in used)
    gap = [max(-1., 2*occupancy_lo - 1.), min(occupancy[str(k)][1] - report[str(k)][0] for k in used)]
    # Inconsistent projected limits can occur on a failure of the joint
    # coverage event. Do not draw a decision from an empty intersection.
    coherent = gap[0] <= gap[1] and occupancy_lo + molecular_lo <= 1. + 1e-12
    if not coherent:
        gap, molecular_lo = [-1., 1.], 0.
    return {"confidence": confidence, "cumulative_molecular_intervals": report,
            "occupancy_intervals": occupancy,
            "implied_deep_contrast": {
                "depth": max(basis), "depths_used": used, "confidence": confidence,
                "finite_sample": True, "common_resolution": True, "empirical_pair_constraints_feasible": empirical_pairs_feasible,
                "consistent_projected_intervals": coherent, "deep_molecular_lower": molecular_lo,
                "occupancy_minus_deep_molecular_interval": gap,
                "ordering": "molecular" if gap[1] < 0 else "occupancy" if gap[0] > 0 else "unresolved",
                "assumption": "The retained lower-depth laws are exchangeable thinnings of the population's "
                              "deep readout within native state, arm, stratum and library depth.",
            },
            "scope": "Joint finite-sample coverage across planned lower depths and registered mappings. "
                     "The implied deep result uses this family alone and applies to the reported common mapping. "
                     "A first-moment relaxation uses only the one-transcript bound. Zero-read cells retain "
                     "unknown molecular outcomes."}
