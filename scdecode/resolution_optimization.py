"""Primal allocations and global optimality certificates on an anchor component."""

from itertools import product
from math import prod
import heapq

import numpy as np
from scipy.optimize import linprog, minimize_scalar

from .population import _completion_bounds


DEFAULTS = {"tolerance": 1e-5, "max_vertices": 512, "max_nodes": 64, "max_variables": 20000}
_SEARCH_OBJECTIVES = ("gap", "molecular", "total")


def settings(options):
    options = dict(options or {})
    if set(options) - DEFAULTS.keys():
        raise ValueError(f"Unknown resolution options: {sorted(set(options) - DEFAULTS.keys())}")
    values = DEFAULTS | options
    if (
        not isinstance(values["tolerance"], (int, float, np.integer, np.floating))
        or isinstance(values["tolerance"], (bool, np.bool_))
        or not np.isfinite(values["tolerance"])
        or values["tolerance"] < 0
    ):
        raise ValueError("resolution tolerance must be finite and nonnegative")
    for key in ("max_vertices", "max_nodes", "max_variables"):
        if not isinstance(values[key], (int, np.integer)) or isinstance(values[key], bool) or values[key] < 1:
            raise ValueError(f"resolution {key} must be a positive integer")
    return values


def _occupancy_energy(p):
    a, b = (p[1] + p[2]) / 2, (p[0] + p[3]) / 2
    return 0.5 * np.square(np.sqrt(a) - np.sqrt(b)).sum()


def _occupancy(arms, indices, options):
    """Maximize a convex function at vertices. Minimize it with affine minorants."""
    size = len(indices[0])
    fixed = np.zeros((4, size))
    rows = []
    for h, arm in enumerate(arms):
        idx = indices[h // 2]
        for i in np.unique(idx[idx >= 0]):
            edges = np.flatnonzero(idx == i)
            mass = arm[i].sum()
            if not mass:
                continue
            if len(edges) == 1:
                fixed[h, edges] = mass
            else:
                rows.append((h, edges, mass))
    p = fixed.copy()
    for h, edges, mass in rows:
        p[h, edges] = mass / len(edges)
    cap = p.sum() / 4
    pmin, pmax = p.copy(), p.copy()
    lower = 0.5 * (np.sqrt((p[1] + p[2]).sum() / 2) - np.sqrt((p[0] + p[3]).sum() / 2)) ** 2
    # AM-GM gives sqrt(ab) <= (t*a+b/t)/2 at any t>0. Maximizing
    # its affine RHS puts each native row's complete mass on one incident edge.
    iterations = 0
    for _ in range(options["max_nodes"]):
        iterations += 1
        a, b = (p[1] + p[2]) / 2, (p[0] + p[3]) / 2
        t = np.sqrt((b + 1e-18) / (a + 1e-18))
        coeff = np.stack((1 / t, t, t, 1 / t)) / 4
        vertex = fixed.copy()
        for h, edges, mass in rows:
            vertex[h, edges[np.argmax(coeff[h, edges])]] = mass
        lower = max(lower, cap - np.sum(vertex * coeff))
        if _occupancy_energy(p) - lower <= options["tolerance"]:
            break
        step = minimize_scalar(
            lambda s: _occupancy_energy((1 - s) * p + s * vertex), bounds=(0, 1), method="bounded"
        ).x
        p = (1 - step) * p + step * vertex
        if _occupancy_energy(p) < _occupancy_energy(pmin):
            pmin = p.copy()
    n_vertices = prod(len(edges) for _, edges, _ in rows)
    upper = cap - np.sqrt((fixed[1] + fixed[2]) * (fixed[0] + fixed[3])).sum() / 2
    seen = 0
    for assignment in product(*(edges for _, edges, _ in rows)):
        v = fixed.copy()
        for (h, _, mass), e in zip(rows, assignment, strict=True):
            v[h, e] = mass
        if _occupancy_energy(v) > _occupancy_energy(pmax):
            pmax = v
        seen += 1
        if seen == options["max_vertices"] or upper - _occupancy_energy(pmax) <= options["tolerance"]:
            break
    if seen == n_vertices:
        upper = _occupancy_energy(pmax)
    return (
        (pmin, pmax),
        np.array([max(0.0, min(lower, _occupancy_energy(pmin))), max(upper, _occupancy_energy(pmax))]),
        seen,
        n_vertices,
        iterations,
    )


def _energy_extremes(joint):
    """Source extrema at a fixed joint allocation, completing zero-mass conditionals."""
    p = joint.sum(axis=-1)
    a, b = (p[1] + p[2]) / 2, (p[0] + p[3]) / 2
    f = np.divide(joint, p[:, :, None], out=np.zeros_like(joint), where=p[:, :, None] > 0)
    u, v = (f[1] + f[2]) / 2, (f[0] + f[3]) / 2
    occupancy = _occupancy_energy(p)
    molecular_by_gap_endpoint = np.zeros(2)
    undefined = {}
    for e in range(len(a)):
        if not (a[e] and b[e]):
            continue
        free_u = (p[1, e] == 0) * 0.5 + (p[2, e] == 0) * 0.5
        free_v = (p[0, e] == 0) * 0.5 + (p[3, e] == 0) * 0.5
        if free_u or free_v:
            pair = _completion_bounds(u[e], v[e], free_u, free_v, return_laws=True)
            # Largest molecular energy realizes the smallest signed gap.
            laws = pair[::-1]
            undefined[e] = laws
        else:
            laws = ((u[e], v[e]),) * 2
        molecular_by_gap_endpoint += np.sqrt(a[e] * b[e]) * np.array(
            [0.5 * np.square(np.sqrt(x) - np.sqrt(y)).sum() for x, y in laws]
        )
    molecular = molecular_by_gap_endpoint[::-1]
    return np.stack((occupancy - molecular_by_gap_endpoint, molecular, occupancy + molecular)), undefined


class _Domain:
    """Product of native arm/state/count-atom allocation polytopes.

    Positive-depth short-count groups add linear thinning equality constraints.
    Every destination coordinate identifies one admissible edge and deep atom.
    """

    def __init__(self, arms, indices, shallow, options):
        self.edges = len(indices[0])
        self.atoms = arms[0].shape[1] - 1
        self.fixed = np.zeros((4, self.edges, self.atoms))
        self.groups = []
        self.fixed_shallow = []
        self.fixed_residual = 0.0
        self.nvar = 0
        self.unavailable = None
        for h, arm in enumerate(arms):
            idx = indices[h // 2]
            for i in np.unique(idx[idx >= 0]):
                edges = np.flatnonzero(idx == i)
                if len(edges) == 1:
                    self.fixed[h, edges[0]] += arm[i, :-1]
                else:
                    for z in np.flatnonzero(arm[i, :-1]):
                        self.add(h, i, edges, [z], arm[i, z])
                missing = arm[i, -1]
                for depth, (q, kernel) in shallow[h].items():
                    moments = q[i]
                    amount = moments.sum()
                    if amount:
                        self.add(h, i, edges, np.arange(self.atoms), amount, kernel, moments, depth)
                        missing -= amount
                if missing < -1e-9:
                    raise ValueError("Shallow groups exceed native molecular missing mass")
                if missing > 0:
                    self.add(h, i, edges, np.arange(self.atoms), missing)
        self.dest = (
            np.concatenate([g["dest"] for g in self.groups]) if self.groups else np.array([], dtype=int)
        )
        self.start = np.concatenate([g["start"] for g in self.groups]) if self.groups else np.array([])
        self.lo = np.zeros(self.nvar)
        self.hi = (
            np.concatenate([np.full(len(g["dest"]), g["amount"]) for g in self.groups])
            if self.groups
            else np.array([])
        )
        self.node_enabled = self.nvar <= options["max_variables"]

    def add(self, h, i, edges, bins, amount, kernel=None, q=None, depth=None):
        bins = np.asarray(bins)
        density = np.full(len(bins), 1 / len(bins))
        if kernel is not None:
            # Zero observed moment categories rule out every deep histogram
            # that could have generated them, regardless of the fine assignment.
            excluded = np.flatnonzero(q == 0)
            if len(excluded):
                allowed = np.asarray(kernel[:, excluded].sum(axis=1)).ravel() == 0
                bins = bins[allowed]
            if len(bins):
                eq = kernel[bins].T.tocsr()
                fit = linprog(
                    np.zeros(len(bins)),
                    A_eq=eq,
                    b_eq=q / amount,
                    bounds=(0, None),
                    method="highs",
                    options={"primal_feasibility_tolerance": 1e-9},
                )
            if not len(bins) or not fit.success or np.max(abs(eq @ fit.x - q / amount)) > 1e-9:
                self.unavailable = (
                    "The empirical shallow thinning equalities have no verified feasible completion."
                )
                return
            density = np.maximum(fit.x, 0.0)
            density /= density.sum()
            if np.max(np.abs(eq @ density - q / amount)) > 1e-9:
                self.unavailable = "Shallow completion failed the numerical primal feasibility tolerance."
                return
        dest = ((h * self.edges + edges[:, None]) * self.atoms + bins).ravel()
        if len(dest) == 1:
            self.fixed.ravel()[dest[0]] += amount
            if depth is not None:
                self.fixed_residual = max(self.fixed_residual, np.max(abs(eq @ (amount * density) - q)))
                self.fixed_shallow.append(
                    {
                        "arm": h,
                        "native_state": int(i),
                        "depth": depth,
                        "slots": edges,
                        "atoms": bins,
                        "joint": np.array([[amount]]),
                    }
                )
            return
        start = np.tile(amount * density / len(edges), len(edges))
        eq = None if kernel is None else kernel[np.tile(bins, len(edges))].T.tocsr()
        self.groups.append(
            dict(
                h=h,
                i=int(i),
                edges=edges,
                bins=bins,
                amount=amount,
                start=start,
                dest=dest,
                eq=eq,
                q=q,
                depth=depth,
                sl=slice(self.nvar, self.nvar + len(dest)),
            )
        )
        self.nvar += len(dest)

    def tensor(self, x):
        return self.fixed + np.bincount(self.dest, weights=x, minlength=self.fixed.size).reshape(
            self.fixed.shape
        )

    def for_occupancy(self, target):
        x = self.start.copy()
        for g in self.groups:
            probs = target[g["h"], g["edges"]]
            # Negative or zero total cannot occur for a positive native group.
            atom = g["start"].reshape(len(probs), -1).sum(axis=0)
            x[g["sl"]] = (probs[:, None] / probs.sum() * atom).ravel()
        return x

    def project(self, lo, hi):
        """Intersect each box with its native mass simplex; find an admissible interior point."""
        point = np.zeros(self.nvar)
        feasible = True
        for g in self.groups:
            sl, amount = g["sl"], g["amount"]
            lower, upper = lo[sl], hi[sl]
            if lower.sum() > amount + 1e-13 or upper.sum() < amount - 1e-13:
                return None, False
            # Outward rounding keeps equality/vertex boxes in the cover.
            lower[:] = np.maximum(lower, amount - upper.sum() + upper - 2e-15)
            upper[:] = np.minimum(upper, amount - lower.sum() + lower + 2e-15)
            if (upper < lower - 1e-13).any():
                return None, False
            upper[:] = np.maximum(upper, lower)
            if g["eq"] is None:
                left = max(0.0, amount - lower.sum())
                width = (upper - lower).sum()
                point[sl] = lower if not width else lower + np.clip(left / width, 0, 1) * (upper - lower)
                total = point[sl].sum()
                if total > 0:
                    point[sl] *= amount / total
                else:
                    feasible = False
            else:
                # Bound the search by the linear moment equalities. A solver
                # failure alone cannot remove a box from the outer certificate.
                eq = g["eq"]
                if (eq @ lower > g["q"] + 1e-13).any() or (eq @ upper < g["q"] - 1e-13).any():
                    return None, False
                fit = linprog(
                    np.zeros(len(lower)),
                    A_eq=eq,
                    b_eq=g["q"] / amount,
                    bounds=np.column_stack((lower, upper)) / amount,
                    method="highs",
                    options={"primal_feasibility_tolerance": 1e-9},
                )
                if fit.success:
                    candidate = np.maximum(fit.x, 0.0)
                    candidate /= candidate.sum()
                    if np.max(abs(eq @ candidate - g["q"] / amount)) < 1e-9:
                        point[sl] = amount * candidate
                        continue
                feasible = False
        return (point if feasible else None), True

    def enclose(self, lo, hi, occ):
        low, high = self.tensor(lo), self.tensor(hi)
        p_lo = self.fixed.sum(axis=-1)
        p_hi = p_lo.copy()
        for g in self.groups:
            lower = lo[g["sl"]].reshape(len(g["edges"]), -1).sum(axis=1)
            upper = hi[g["sl"]].reshape(len(g["edges"]), -1).sum(axis=1)
            h, e, m = g["h"], g["edges"], g["amount"]
            p_lo[h, e] += np.maximum(lower, m - upper.sum() + upper - 2e-15)
            p_hi[h, e] += np.minimum(upper, m - lower.sum() + lower + 2e-15)
        fl = np.divide(low, p_hi[:, :, None], out=np.zeros_like(low), where=p_hi[:, :, None] > 0)
        fu = np.minimum(
            1.0, np.divide(high, p_lo[:, :, None], out=np.ones_like(high), where=p_lo[:, :, None] > 0)
        )
        al, bl = (p_lo[1] + p_lo[2]) / 2, (p_lo[0] + p_lo[3]) / 2
        au, bu = (p_hi[1] + p_hi[2]) / 2, (p_hi[0] + p_hi[3]) / 2
        ul, vl = (fl[1] + fl[2]) / 2, (fl[0] + fl[3]) / 2
        uu, vu = (fu[1] + fu[2]) / 2, (fu[0] + fu[3]) / 2

        def squared(lower, upper):
            return 0.5 * np.maximum(np.maximum(lower, -upper), 0.0) ** 2, 0.5 * np.maximum(
                lower * lower, upper * upper
            )

        ol, ou = squared(np.sqrt(al) - np.sqrt(bu), np.sqrt(au) - np.sqrt(bl))
        ml, mu = squared(np.sqrt(ul) - np.sqrt(vu), np.sqrt(uu) - np.sqrt(vl))
        mol_lo = np.sum(np.sqrt(al * bl) * ml.sum(axis=1))
        mol_hi = np.sum(np.sqrt(au * bu) * np.minimum(1.0, mu.sum(axis=1)))
        occ_lo, occ_hi = max(occ[0], ol.sum()), min(occ[1], ou.sum())
        cap = self.tensor(self.start).sum() / 4
        gap_bounds = [max(occ_lo - mol_hi, 2 * occ_lo - cap), min(occ_hi - mol_lo, cap - 2 * mol_lo)]
        molecular_bounds = [mol_lo, min(mol_hi, cap - occ_lo)]
        # The total is also the distance on the full labelled joint alphabet.
        # Intersect its direct interval with the occupancy + molecular enclosure.
        joint_lo, joint_hi = squared(
            np.sqrt(al[:, None] * ul) - np.sqrt(bu[:, None] * vu),
            np.sqrt(au[:, None] * uu) - np.sqrt(bl[:, None] * vl),
        )
        total_bounds = [max(occ_lo + mol_lo, joint_lo.sum()), min(cap, occ_hi + mol_hi, joint_hi.sum())]
        rounding = 64 * np.finfo(float).eps * max(1, self.nvar, self.edges) * cap
        bounds = np.array([gap_bounds, molecular_bounds, total_bounds]) + [-rounding, rounding]
        return np.clip(bounds, np.array([[-cap], [0.0], [0.0]]), cap)

    def witness(self, x, endpoint):
        joint = self.tensor(x)
        energies, undefined = _energy_extremes(joint)
        gap, molecular, total = energies
        detail = []
        p = joint.sum(axis=2)
        conditional = np.divide(joint, p[:, :, None], out=np.zeros_like(joint), where=p[:, :, None] > 0)
        for e in np.flatnonzero((p == 0).any(axis=0)):
            if e in undefined:
                chosen = undefined[e][endpoint]
            else:
                # A slot with zero geometric overlap has no molecular energy.
                # Complete it as well so both full labelled laws can be replayed.
                local = joint[:, e].sum(axis=0)
                fallback = local / local.sum() if local.sum() else np.full(self.atoms, 1 / self.atoms)
                filled = np.where(p[:, e, None] > 0, conditional[:, e], fallback)
                chosen = ((filled[1] + filled[2]) / 2, (filled[0] + filled[3]) / 2)
            arm_laws = {}
            for k, members in enumerate(((1, 2), (0, 3))):
                absent = [h for h in members if p[h, e] == 0]
                if absent:
                    floor = conditional[list(members), e].sum(axis=0) / 2
                    pmf = np.maximum(0.0, (chosen[k] - floor) * 2 / len(absent))
                    pmf /= pmf.sum()
                    arm_laws.update({str(h): pmf for h in absent})
            detail.append({"slot": int(e), "transported_conditionals": chosen, "arm_conditionals": arm_laws})
        shallow = [
            {
                "arm": g["h"],
                "native_state": g["i"],
                "depth": g["depth"],
                "slots": g["edges"],
                "atoms": g["bins"],
                "joint": x[g["sl"]].reshape(len(g["edges"]), -1),
            }
            for g in self.groups
            if g["depth"] is not None
        ]
        residual = self.fixed_residual
        for group in self.groups:
            values = x[group["sl"]]
            residual = max(residual, abs(values.sum() - group["amount"]))
            if group["eq"] is not None:
                residual = max(residual, np.max(abs(group["eq"] @ values - group["q"])))
        return {
            "joint": joint,
            "occupancy": float(_occupancy_energy(joint.sum(axis=-1))),
            "molecular": float(molecular[1 - endpoint]),
            "total": float(total[1 - endpoint]),
            "signed_gap": float(gap[endpoint]),
            "empty_state_completions": detail,
            "shallow_allocations": [*self.fixed_shallow, *shallow],
            "max_linear_constraint_residual": float(residual),
        }


def optimize_component(arms, indices, shallow, options):
    """Jointly optimize fitted fine energies on one connected component.

    Across a node the observed atom supplies and short-count moment constraints
    are conserved. Subdivision covers the full feasible domain. A feasible
    allocation bounds an endpoint from the inside; the union of all remaining
    node enclosures bounds it from outside, also when the node budget expires.
    """
    occupancy_points, ocert, seen, vertex_count, iterations = _occupancy(arms, indices, options)
    domain = _Domain(arms, indices, shallow, options)
    occupancy_value = np.array([_occupancy_energy(p) for p in occupancy_points])
    occupancy = {
        "certified_range": ocert,
        "attained_range": occupancy_value,
        "vertices_evaluated": seen,
        "minimum_iterations": iterations,
        "vertex_product": vertex_count if vertex_count.bit_length() < 10000 else None,
        "vertex_enumeration_complete": seen == vertex_count,
        "state_mass_witnesses": occupancy_points,
    }
    if domain.unavailable:
        return {
            "occupancy": occupancy,
            "gap": None,
            "total": None,
            "molecular": None,
            "status": "no_verified_shallow_completion",
            "reason": domain.unavailable,
        }
    occupancy_x = [domain.for_occupancy(p) for p in occupancy_points]
    occupancy["allocations"] = [domain.witness(x, i) for i, x in enumerate(occupancy_x)]
    if domain.atoms == 1:
        occupancy_objective = {
            "certified_range": ocert,
            "attained_range": occupancy_value,
            "allocations": occupancy["allocations"],
        }
        return {
            "occupancy": occupancy,
            "gap": occupancy_objective,
            "total": occupancy_objective,
            "molecular": {
                "certified_range": np.zeros(2),
                "attained_range": np.zeros(2),
                "allocations": occupancy["allocations"],
            },
            "nodes_evaluated": 0,
            "variables": domain.nvar,
            "status": "singleton_molecular_alphabet",
        }

    best = np.tile([np.inf, -np.inf], (len(_SEARCH_OBJECTIVES), 1))
    optima = [[None, None] for _ in _SEARCH_OBJECTIVES]

    def consider(x):
        if x is None:
            return
        val, _ = _energy_extremes(domain.tensor(x))
        improved = np.column_stack((val[:, 0] < best[:, 0], val[:, 1] > best[:, 1]))
        if np.any(improved):
            point = x.copy()
            for objective, endpoint in zip(*np.nonzero(improved)):
                optima[objective][endpoint] = point
            best[improved] = val[improved]

    for x in [domain.start, *occupancy_x]:
        consider(x)
    # Vertices can have truly absent states with admissible conditional
    # completions. Explicit boundary witnesses complement interior box points.
    rng = np.random.default_rng(0)
    if domain.nvar and domain.node_enabled:
        for _ in range(min(12, options["max_vertices"])):
            x = domain.start.copy()
            for g in domain.groups:
                row = x[g["sl"]].reshape(len(g["edges"]), -1)
                probs = row.sum(axis=0)
                row[:] = 0
                if g["eq"] is None and len(g["bins"]) > 1:
                    row[rng.integers(len(row)), rng.integers(len(g["bins"]))] = g["amount"]
                else:
                    row[rng.integers(len(row), size=len(probs)), np.arange(len(probs))] = probs
            consider(x)
    count = 0
    heap = []
    terminal = np.tile([np.inf, -np.inf], (len(_SEARCH_OBJECTIVES), 1))
    numerical_stop = False

    def errors(interval):
        return np.maximum(best[:, 0] - interval[:, 0], interval[:, 1] - best[:, 1])

    def keep(interval):
        terminal[:, 0] = np.minimum(terminal[:, 0], interval[:, 0])
        terminal[:, 1] = np.maximum(terminal[:, 1], interval[:, 1])

    def submit(lo, hi):
        nonlocal count, numerical_stop
        count += 1
        inner, possible = domain.project(lo, hi)
        if not possible:
            return
        consider(inner)
        interval = domain.enclose(lo, hi, ocert)
        error = errors(interval)
        separation = max(error)
        if separation <= options["tolerance"] or not domain.nvar or np.max(hi - lo) <= 1e-13:
            numerical_stop |= separation > options["tolerance"]
            keep(interval)
        else:
            # Preserve the original signed-gap search first. Its boxes also
            # certify total and molecular energies. Use remaining work to
            # tighten the most uncertain additional objective.
            gap_priority = error[0] if error[0] > options["tolerance"] else 0.0
            heapq.heappush(
                heap, (-gap_priority, -separation if not gap_priority else 0.0, count, interval, lo, hi)
            )

    if not domain.nvar:
        certificate = best.copy()
        reason = "fixed_joint_laws"
    elif not domain.node_enabled:
        certificate = domain.enclose(domain.lo, domain.hi, ocert)
        reason = "variable_limit"
    else:
        submit(domain.lo.copy(), domain.hi.copy())
        while heap and count + 2 <= options["max_nodes"]:
            priority, _, serial, interval, lo, hi = heapq.heappop(heap)
            error = errors(interval)
            if max(error) <= options["tolerance"]:
                keep(interval)
                continue
            if priority < 0 and error[0] <= options["tolerance"]:
                heapq.heappush(heap, (0.0, -max(error), serial, interval, lo, hi))
                continue
            split = int(np.argmax(hi - lo))
            mid = (hi[split] + lo[split]) / 2
            left_hi, right_lo = hi.copy(), lo.copy()
            left_hi[split], right_lo[split] = mid, mid
            submit(lo.copy(), left_hi)
            submit(right_lo, hi.copy())
        for box in heap:
            keep(box[3])
        keep(best)
        certificate = terminal
        reason = "node_limit" if heap else "numerical_box_limit" if numerical_stop else "subdivision_complete"
    return {
        "occupancy": occupancy,
        **{
            name: {
                "certified_range": certificate[i],
                "attained_range": best[i],
                "allocations": [
                    domain.witness(x, k if name == "gap" else 1 - k) for k, x in enumerate(optima[i])
                ],
            }
            for i, name in enumerate(_SEARCH_OBJECTIVES)
        },
        "nodes_evaluated": count,
        "variables": domain.nvar,
        "status": reason,
    }
