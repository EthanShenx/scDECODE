"""Attribution over finer, arm- and atom-dependent refinements of a common grouping."""

import numpy as np

from .biological_sources import BIOLOGICAL_SOURCES, biological_molecular_sources
from .population import _compare_stratum, _completion_bounds
from .resolution_optimization import optimize_component, settings


_OBJECTIVE_FIELDS = {"occupancy": "occupancy", "occupancy_minus_molecular": "gap",
                     "molecular": "molecular", "total": "total"}


def _witness_biological_sources(witness, outcomes):
    """Replay the exact conditional laws chosen by this fine allocation."""
    joint = witness["joint"]
    mass = joint.sum(axis=2)
    laws = np.divide(joint, mass[:, :, None], out=np.zeros_like(joint), where=mass[:, :, None] > 0)
    left, right = (laws[1] + laws[2]) / 2, (laws[0] + laws[3]) / 2
    for completion in witness["empty_state_completions"]:
        slot = completion["slot"]
        left[slot], right[slot] = completion["transported_conditionals"]
    overlap = np.sqrt((mass[1] + mass[2]) * (mass[0] + mass[3])) / 2
    components = biological_molecular_sources(left, right, outcomes)
    return {key: float(overlap @ components[key]) for key in BIOLOGICAL_SOURCES}


def _witness_decompositions(strata, field, outcomes):
    """Assemble each extremizing allocation across strata and common components."""
    def energies(top, occupancy, molecular):
        return {"type": top, "within_type": max(0., occupancy - top), "occupancy": occupancy,
                "molecular": molecular, "total": None if molecular is None else occupancy + molecular,
                "occupancy_minus_molecular": None if molecular is None else occupancy - molecular}

    endpoints = {}
    for k, label in enumerate(("lower", "upper")):
        by_type = {}
        sources_by_type = {}
        for stratum in strata:
            weight = stratum["weight"]
            for kind, top in stratum["type_energy_by_type"].items():
                by_type.setdefault(kind, [0., 0., 0.])[0] += weight * top
            for component in stratum["components"]:
                source = component[field]
                if source is None:
                    return None
                kind = component["type"]
                values = by_type[kind]
                sources = sources_by_type.setdefault(kind, dict.fromkeys(BIOLOGICAL_SOURCES, 0.0))
                if "allocations" not in source:
                    # Native occupancy still has an attainable assignment when
                    # a shallow molecular constraint has no verified completion.
                    values[1] += weight * source["attained_range"][k]
                    values[2] = None
                else:
                    witness = source["allocations"][k]
                    values[1] += weight * witness["occupancy"]
                    if values[2] is not None:
                        values[2] += weight * witness["molecular"]
                        if outcomes is not None:
                            for key, value in _witness_biological_sources(witness, outcomes).items():
                                sources[key] += weight * value
        mol = None if any(v[2] is None for v in by_type.values()) else sum(v[2] for v in by_type.values())
        summary = energies(sum(v[0] for v in by_type.values()), sum(v[1] for v in by_type.values()), mol)
        summary["by_type"] = {kind: energies(*v) for kind, v in by_type.items()}
        if outcomes is not None:
            for kind, sources in sources_by_type.items():
                summary["by_type"][kind].update(sources if by_type[kind][2] is not None else
                                                dict.fromkeys(BIOLOGICAL_SOURCES))
            for key in BIOLOGICAL_SOURCES:
                summary[key] = sum(v[key] for v in sources_by_type.values()) if mol is not None else None
        endpoints[label] = summary
    return endpoints


def _fine_biological_bounds(common, molecular, ambiguous, outcomes, optimization_strata):
    if molecular is None:
        return dict.fromkeys(BIOLOGICAL_SOURCES)
    if not len(ambiguous):
        return {key: common["bounds"][key] for key in BIOLOGICAL_SOURCES}
    if outcomes[0].sum() == 1:
        return dict(zip(BIOLOGICAL_SOURCES, (molecular, [0., 0.], [0., 0.]), strict=True))
    # Unsplit common groups have exactly the same conditional-law contributions
    # in every refinement. In the other groups only the total molecular cap is known.
    fixed = np.ones(len(common["types"]), dtype=bool)
    fixed[ambiguous] = False
    retained = {key: sum(s["weight"] * np.asarray(s["biological_bounds_by_state"][key])[fixed].sum(axis=0)
                         for s in common["strata"]) for key in BIOLOGICAL_SOURCES}
    ambiguous_cap = sum(s["weight"] * sum(c["molecular"]["certified_range"][1] for c in s["components"]
                                          if not fixed[c["common_column"]]) for s in optimization_strata)
    bounds = {}
    for key, (lo, hi) in retained.items():
        other_lower = sum(v[0] for k, v in retained.items() if k != key)
        upper = min(hi + ambiguous_cap, molecular[1] - other_lower)
        bounds[key] = [lo, max(lo, upper)]
    if outcomes.shape[1] <= 2:
        bounds["molecular_dependence"] = [0., 0.]
    return bounds


def _slots(mapping, populations):
    """Each permitted shared edge or private refinement lies within one coarse cell."""
    native_types = [[t for t, _ in p.states] for p in populations]
    left, right, types = mapping.expanded_kernels(left_types=native_types[0], right_types=native_types[1])
    parents = (left.argmax(axis=1), right.argmax(axis=1))
    pairs = list(mapping.edges)
    for side, kernel in enumerate((left, right)):
        linked = {edge[side] for edge in mapping.edges}
        for i in range(len(kernel)):
            if mapping.allow_unmatched or i not in linked:
                pairs.append((i, -1) if side == 0 else (-1, i))
    left_idx, right_idx = np.asarray(pairs, dtype=int).T
    parent = np.array([parents[0][i] if i >= 0 else parents[1][j] for i, j in pairs])
    return (left_idx, right_idx), parent, types


def _native_masses(populations, rows):
    """The last column is captured mass without a scored molecular outcome."""
    arms = []
    for k, indices in enumerate(rows):
        pop = populations[k // 2]
        molecular = np.asarray(pop.joint)[indices].mean(axis=0)
        missing = getattr(pop, "missing_mass", None)
        absent = np.zeros(len(molecular)) if missing is None else np.asarray(missing)[indices].mean(axis=0)
        arms.append(np.column_stack((molecular, absent)))
    return arms


def _allocate(arms, indices, strategy):
    """Construct a feasible refinement without duplicating a native state or atom."""
    output = []
    for arm, native in enumerate(arms):
        source, partner = indices if arm < 2 else indices[::-1]
        has_source = source >= 0
        s, p = source[has_source], partner[has_source]
        weights = np.ones((len(s), native.shape[1]))
        if strategy == "same_condition_partner":
            # Use the other species in the SAME condition. First match each outcome
            # atom, falling back to occupancy, then uniform when there is no overlap.
            opposite = arms[(arm + 2) % 4]
            scores = np.zeros_like(weights)
            scores[p >= 0] = opposite[p[p >= 0]]
            totals = np.zeros_like(native)
            np.add.at(totals, s, scores)
            occupancy = scores.sum(axis=1)
            fallback = np.where(totals.sum(axis=1)[s] > 0, occupancy, 1.)
            weights = np.where(totals[s] > 0, scores, fallback[:, None])
        sums = np.zeros_like(native)
        np.add.at(sums, s, weights)
        result = np.zeros((len(source), native.shape[1]))
        result[has_source] = native[s] * (weights / sums[s])
        output.append(result)
    return np.stack(output)


def _fine_bounds(arms, indices, parent, coarse):
    """Project feasible row-by-atom refinements onto component Hellinger energies.

    The envelope retains deterministic native rows exactly. Ambiguous rows can
    split their mass arbitrarily among incident edges in each arm. Independent
    extrema of edge contributions can be incompatible; the returned intervals
    are conservative, with component totals and their affinity imposing caps.
    """
    mass_lo, mass_hi, floors = [], [], []
    for j, arm in enumerate(arms):
        idx = indices[j // 2]
        active = idx >= 0
        degree = np.bincount(idx[active], minlength=len(arm))
        possible = np.zeros(len(idx))
        possible[active] = arm.sum(axis=1)[idx[active]]
        mandatory = np.zeros(len(idx), dtype=bool)
        mandatory[active] = degree[idx[active]] == 1
        mass_lo.append(possible * mandatory)
        mass_hi.append(possible)
        floor = np.zeros((len(idx), arm.shape[1] - 1))
        fixed = mandatory & (possible > 0)
        floor[fixed] = arm[idx[fixed], :-1] / possible[fixed, None]
        floors.append(floor)
    a_lo, b_lo = (mass_lo[1] + mass_lo[2]) / 2, (mass_lo[3] + mass_lo[0]) / 2
    a_hi, b_hi = (mass_hi[1] + mass_hi[2]) / 2, (mass_hi[3] + mass_hi[0]) / 2
    f, g = (floors[1] + floors[2]) / 2, (floors[3] + floors[0]) / 2
    low = np.sqrt(a_lo) - np.sqrt(b_hi)
    high = np.sqrt(a_hi) - np.sqrt(b_lo)
    occupancy_lo = 0.5 * np.maximum(np.maximum(low, -high), 0.) ** 2
    occupancy_hi = 0.5 * np.maximum(low**2, high**2)
    overlap_lo, overlap_hi = np.sqrt(a_lo * b_lo), np.sqrt(a_hi * b_hi)
    result = {name: np.zeros(2) for name in ("occupancy", "molecular", "total", "occupancy_minus_molecular")}
    change = {name: np.zeros(2) for name in result}
    a, b = coarse["transported_mass"]
    boundaries = np.cumsum(np.bincount(parent, minlength=len(a)))[:-1]
    component_edges = np.split(np.argsort(parent, kind="stable"), boundaries)
    for c, (pa, pb, members) in enumerate(zip(a, b, component_edges, strict=True)):
        coarse_occ = 0.5 * (np.sqrt(pa) - np.sqrt(pb)) ** 2
        cap = (pa + pb) / 2
        if len(members) == 1:
            occ = np.repeat(coarse_occ, 2)
            mol = np.asarray(coarse["molecular_bounds_by_state"][c])
        else:
            occ = np.array([max(coarse_occ, occupancy_lo[members].sum()),
                            min(cap, occupancy_hi[members].sum())])
            mol = np.zeros(2)
            for e in members[overlap_hi[members] > 0]:
                # Each conditional law must contain the known molecular floors.
                free_f = max(0., 1. - f[e].sum())
                free_g = max(0., 1. - g[e].sum())
                distances = _completion_bounds(f[e], g[e], free_f, free_g)
                mol += distances * [overlap_lo[e], overlap_hi[e]]
            # Sum of fine-state geometric overlaps is cap minus fine occupancy.
            mol[1] = min(mol[1], max(0., cap - occ[0]))
            occ[1] = min(occ[1], max(0., cap - mol[0]))
        total = np.array([occ[0] + mol[0], min(cap, occ[1] + mol[1])])
        gap = occ - mol[::-1]
        if len(members) > 1:
            common_molecular = np.asarray(coarse["molecular_bounds_by_state"][c])
            change["occupancy"] += np.maximum(0., occ - coarse_occ)
            change["molecular"] += mol - common_molecular[::-1]
            change["total"] += total - (coarse_occ + common_molecular[::-1])
            change["occupancy_minus_molecular"] += gap - (coarse_occ - common_molecular)
        result["occupancy"] += occ
        result["molecular"] += mol
        result["total"] += total
        result["occupancy_minus_molecular"] += gap
    result["type"] = np.asarray(coarse["bounds"]["type"])
    result["within_type"] = np.maximum(0., result["occupancy"] - result["type"])
    return result, change


def _fine_gap_confidence(common, direct, name, ambiguous, weights, singleton_atom, inherited):
    """Transfer common confidence events without combining different sampling regimes."""
    if common["inference"] is None:
        return {}
    inference = common["inference"]
    energy = inference["energy_intervals"]
    common_gaps = {"finite_sample": np.asarray(energy["occupancy"]) - np.asarray(energy["molecular"])[::-1]}
    if direct is not None:
        common_gaps["direct"] = direct["mappings"][name]["intervals"]["occupancy_minus_molecular"]

    # Fixed-slot energies persist exactly. For ambiguous slots C is their
    # combined mean transported mass. For every refinement, O_f >= O_common
    # there and O_f + M_f <= C. All component bounds below share a single
    # finite-sample confidence event across strata, columns and maps.
    fixed_lower_gap = fixed_upper_gap = ambiguous_occ_lower = cap_upper = 0.
    fixed_molecular_upper = fixed_molecular_lower = 0.
    if ambiguous.any():
        for w, band in zip(weights, inference["response_bands"], strict=True):
            raw = band["occupancy"]
            lo, hi = np.asarray(raw["lower"]), np.asarray(raw["upper"])
            state_lo = np.maximum(np.maximum(lo, -hi), 0.) ** 2
            state_hi = np.maximum(lo**2, hi**2)
            mol = np.asarray(band["molecular_energy_by_state"])[~ambiguous].sum(axis=0)
            if singleton_atom:
                mol = np.zeros(2)
            fixed_lower_gap += w * (state_lo[~ambiguous].sum() - mol[1])
            fixed_upper_gap += w * (state_hi[~ambiguous].sum() - mol[0])
            ambiguous_occ_lower += w * state_lo[ambiguous].sum()
            fixed_molecular_lower += w * mol[0]
            fixed_molecular_upper += w * mol[1]
            cap_upper += w * np.mean([
                min(np.sum(np.asarray(arm["upper"])[ambiguous]), 1 - np.sum(np.asarray(arm["lower"])[~ambiguous]))
                for arm in band["arm_state_mass"]
            ])

    output = {}
    for regime, common_gap in common_gaps.items():
        meta = inherited[regime]
        if not ambiguous.any():
            interval = common_gap
            rule = "The fine and common partitions coincide."
        else:
            lower = meta["lower"] if singleton_atom else 2 * meta["lower"] - 1
            upper = 1.
            rule = ("The molecular energy is zero on the singleton outcome alphabet."
                    if singleton_atom else "Fine occupancy exceeds or equals common occupancy, and fine total is at most one.")
            if regime == "finite_sample":
                local_lower = (fixed_lower_gap + ambiguous_occ_lower if singleton_atom
                               else fixed_lower_gap + 2 * ambiguous_occ_lower - cap_upper)
                lower = max(lower, local_lower)
                if not singleton_atom:
                    lower = max(lower, meta["lower"] - fixed_molecular_upper - cap_upper + ambiguous_occ_lower)
                upper = min(upper, fixed_upper_gap + cap_upper, 1 - 2 * fixed_molecular_lower)
                rule += " Simultaneous bounds retain fixed-slot energies and cap ambiguous-slot mass."
            interval = [lower, upper]
        lo, hi = np.clip(interval, -1., 1.).tolist()
        output[regime] = {**{k: v for k, v in meta.items() if k != "lower"}, "interval": [lo, hi], "rule": rule,
                          "dominant_source": "occupancy" if lo > 0 else "molecular" if hi < 0 else None}
    return output


def resolution_report(mapping, populations, groups, weights, common, direct=None, options=None, outcomes=None):
    """Bound fine sources over allocations preserving every donor-arm state/atom law.

    Every native joint atom (including missing molecular mass) may be divided
    across its incident fine labels. Allocations may differ by arm and donor.
    Applying an arm-level conditional allocation to each donor's atoms
    realizes any compatible arm mean split. A zero-mass conditional can be
    completed as in the primary transport. No exchangeability of a latent
    split across control and disease is imposed.
    """
    options = settings(options)
    indices, parent, types = _slots(mapping, populations)
    fine_types = [types[c] for c in parent]
    by_component = np.bincount(parent, minlength=len(types))
    ambiguous = np.flatnonzero(by_component > 1)
    has_shallow = any(getattr(p, "shallow_laws", None) for p in populations)
    if has_shallow:
        from .shallow import kernels_for
        thinning = kernels_for(outcomes)
    strategies = ("equal_incident", "same_condition_partner") if len(ambiguous) and not has_shallow else ()
    witnesses = {s: {"bounds": {}, "arm_state_mass_by_stratum": []} for s in strategies}
    aggregate = {}
    change = {}
    optimization_strata = []
    attained = {k: np.zeros(2) for k in _OBJECTIVE_FIELDS}
    all_feasible = True
    for (key, weight), detail in zip(weights.items(), common["strata"], strict=True):
        arms = _native_masses(populations, groups[key])
        bounds, shifts = _fine_bounds(arms, indices, parent, detail)
        constraints = [{} for _ in range(4)]
        if has_shallow:
            for h, rows in enumerate(groups[key]):
                for depth, data in (populations[h // 2].shallow_laws or {}).items():
                    constraints[h][depth] = (np.asarray(data)[rows].mean(axis=0), thinning[min(depth, 2)])
        records = []
        cert = {k: np.zeros(2) for k in attained}
        for c in range(len(types)):
            slots = np.flatnonzero(parent == c)
            local = optimize_component(arms, tuple(x[slots] for x in indices), constraints, options)
            for source, field in _OBJECTIVE_FIELDS.items():
                item = local[field]
                if item is None:
                    all_feasible = False
                    cert[source] = np.array([-np.inf, np.inf])
                else:
                    cert[source] += item["certified_range"]
                    attained[source] += weight * item["attained_range"]
            records.append({"common_column": c, "type": types[c], "fine_slots": slots, **local})
        optimization_strata.append({"covariates": detail["covariates"], "weight": weight, "components": records,
                                    "type_energy_by_type": {k: v["type"] for k, v in detail["by_type"].items()}})
        coarse_gap = np.asarray(detail["bounds"]["occupancy"]) - np.asarray(detail["bounds"]["molecular"])[::-1]
        for source in _OBJECTIVE_FIELDS:
            parent_range = coarse_gap if source == "occupancy_minus_molecular" else detail["bounds"][source]
            bounds[source] = np.array([max(bounds[source][0], cert[source][0]),
                                       min(bounds[source][1], cert[source][1])])
            movement = bounds[source] - np.asarray(parent_range)[::-1]
            shifts[source] = np.array([max(shifts[source][0], movement[0]), min(shifts[source][1], movement[1])])
        bounds["within_type"] = np.maximum(0., bounds["occupancy"] - bounds["type"])
        bounds["molecular"] = np.array([max(bounds["molecular"][0], bounds["occupancy"][0] - bounds["occupancy_minus_molecular"][1]),
                                        min(bounds["molecular"][1], bounds["occupancy"][1] - bounds["occupancy_minus_molecular"][0])])
        bounds["total"] = np.array([max(bounds["total"][0], bounds["occupancy"][0] + bounds["molecular"][0]),
                                    min(bounds["total"][1], bounds["occupancy"][1] + bounds["molecular"][1])])
        for destination, source in ((aggregate, bounds), (change, shifts)):
            for name, interval in source.items():
                destination[name] = destination.get(name, 0.) + weight * interval
        for strategy, witness in witnesses.items():
            allocated = _allocate(arms, indices, strategy)
            missing = allocated[:, :, -1]
            extra = {"missing_mass": missing} if np.any(missing) else {}
            bounds = _compare_stratum(allocated[:, :, :-1], fine_types, None, details=False, **extra)
            bounds["occupancy_minus_molecular"] = np.asarray(bounds["occupancy"]) - np.asarray(bounds["molecular"])[::-1]
            witness["arm_state_mass_by_stratum"].append(allocated.sum(axis=2))
            for name, limits in bounds.items():
                witness["bounds"][name] = witness["bounds"].get(name, 0.) + weight * np.asarray(limits)
    lower, inherited = None, {}
    if common["inference"] is not None:
        lower = common["inference"]["energy_intervals"]["occupancy"][0]
        inherited["finite_sample"] = {"lower": lower, "confidence": common["inference"]["confidence"],
                                      "coverage": "finite_sample", "method": common["inference"]["method"]}
    if direct is not None:
        per_map = direct["mappings"][mapping.name]
        fallback = per_map["status"] == "finite_sample_fallback"
        inherited["direct"] = {
            "lower": per_map["intervals"]["occupancy"][0], "confidence": direct["confidence"],
            "coverage": "finite_sample" if fallback else "pointwise_asymptotic_with_finite_sample_mass_protection",
            "status": per_map["status"], "method": common["inference"]["method"] if fallback else direct["method"],
        }
    analysis = {
        "common_mapping": mapping.name,
        "common_group_rule": "Connected components of the admissible independent-anchor graph; isolated states are private.",
        "anchor_rule": {"max_distance": mapping.max_distance, "tie_tolerance": mapping.tie_tolerance,
                        "eligible_edges": len(mapping.edges),
                        "mode": "distance_cutoff" if mapping.tie_tolerance is None else "distance_and_mutual_nearest_slack"},
        "fine_slots": [{"common_column": int(c), "left_state": int(i) if i >= 0 else None,
                        "right_state": int(j) if j >= 0 else None}
                       for c, i, j in zip(parent, *indices, strict=True)],
        "ambiguous_common_columns": ambiguous.tolist(),
        "allow_unmatched": mapping.allow_unmatched,
        "fine_bounds": aggregate,
        "fine_minus_common": change,
        "fine_bound_scope": ("Conservative identification bounds at fitted donor means over arm- and "
                             "atom-specific native allocations and missing conditional laws."),
        "fine_sampling_scope": ("Fine occupancy confidence lower bounds and fine gap confidence intervals "
                                "cover every admissible refinement under the indicated coverage regime. "
                                "fine_bounds and fine_minus_common describe identification at fitted donor means."
                                if lower is not None else "No donor confidence bounds requested or available."),
        "fine_occupancy_confidence_lower": lower,
        "fine_occupancy_confidence_level": common["inference"]["confidence"] if lower is not None else None,
        "fine_occupancy_confidence_method": common["inference"]["method"] if lower is not None else None,
        "fine_occupancy_confidence_lowers": inherited,
        "fine_gap_confidence_intervals": _fine_gap_confidence(
            common, direct, mapping.name, by_component > 1, weights.values(),
            np.asarray(populations[0].joint).shape[-1] == 1, inherited),
        "allocation_witnesses": witnesses,
    }
    if not len(ambiguous) and common["inference"] is not None:
        analysis["fine_sampling_scope"] = "Fine slots coincide with the fitted common grouping and inherit its intervals."
        analysis["fine_simultaneous_intervals"] = common["inference"]["energy_intervals"]
    objectives = {}
    attained["type"] = np.asarray(aggregate["type"]).copy()
    attained["within_type"] = np.maximum(0., attained["occupancy"] - attained["type"])
    witness_rows = {}
    for source, inner in attained.items():
        outer = aggregate[source].copy()
        available = all_feasible or source in ("type", "within_type", "occupancy")
        if available:
            # Expand a few ulps for accumulated floating-point arithmetic, keeping
            # exact zero/equality certificates representable.
            outer = [min(outer[0], inner[0]), max(outer[1], inner[1])]
            aggregate[source] = np.asarray(outer)
            error = np.maximum(0., [inner[0] - outer[0], outer[1] - inner[1]])
        else:
            error = None
        field = _OBJECTIVE_FIELDS.get(source, "occupancy")
        if available and field not in witness_rows:
            witness_rows[field] = _witness_decompositions(optimization_strata, field, outcomes)
        objectives[source] = {"certified_range": outer if available else None,
                              "attained_range": inner if available else None,
                              "endpoint_optimality_gap": error,
                              "within_tolerance": bool(available and np.max(error) <= options["tolerance"]),
                              "allocation_field": field, "endpoint_decompositions": witness_rows.get(field),
                              "optimization_method": ("invariant type masses" if source == "type" else
                                "occupancy minus invariant type energy" if source == "within_type" else
                                "simplex occupancy optimization" if source == "occupancy" else
                                "joint atom allocation with gap-prioritized subdivision")}
    gap = objectives["occupancy_minus_molecular"]["certified_range"]
    if not all_feasible:
        analysis["shallow_constraint_relaxation"] = {
            "reason": "At least one native state-depth law has no verified deep extension. These outer "
                      "ranges omit its exact pair constraint.",
            "fine_bounds": dict(aggregate), "fine_minus_common": dict(change),
        }
        for key in ("molecular", "total", "occupancy_minus_molecular"):
            analysis["fine_bounds"][key] = None
            analysis["fine_minus_common"][key] = None
    if outcomes is not None:
        biological = _fine_biological_bounds(common, analysis["fine_bounds"]["molecular"], ambiguous, outcomes,
                                             optimization_strata)
        analysis["fine_bounds"].update(biological)
        for key, interval in biological.items():
            coarse = common["bounds"][key]
            analysis["fine_minus_common"][key] = (
                None if interval is None else [0., 0.] if not len(ambiguous)
                else np.asarray(interval) - np.asarray(coarse)[::-1]
            )
        analysis["biological_bound_scope"] = (
            "Fixed common groups retain their measured bounds. Ambiguous groups share the remaining "
            "fine molecular energy. The resulting component enclosures can be wider than attainable ranges. "
            "The endpoint decompositions give the simultaneous components of each feasible witness."
        )
    fine_decisions = analysis["fine_gap_confidence_intervals"]
    if fine_decisions:
        finite_sign = fine_decisions["finite_sample"]["dominant_source"] if all_feasible else None
        for decision in fine_decisions.values():
            nominal_sign = decision["dominant_source"]
            decision["nominal_dominant_source"] = nominal_sign
            decision["dominant_source"] = nominal_sign if nominal_sign == finite_sign else None
    analysis["resolution_optimization"] = {
        "settings": options, "strata": optimization_strata, "objectives": objectives,
        "status": "feasible" if all_feasible else "no_verified_shallow_completion",
        "optimization_status": ("no_verified_shallow_completion" if not all_feasible else
                                "tolerance_met" if all(objectives[k]["within_tolerance"]
                                                       for k in ("occupancy", "occupancy_minus_molecular")) else
                                "residual_gap_reported"),
        "decomposition_optimization_status": ("no_verified_shallow_completion" if not all_feasible else
                                "tolerance_met" if all(v["within_tolerance"] for v in objectives.values()) else
                                "residual_gap_reported"),
        "fitted_dominant_source": ("occupancy" if gap[0] > 1e-12 else "molecular" if gap[1] < -1e-12 else None)
                                 if gap is not None else None,
        "numerical_feasibility_tolerance": 1e-9,
        "endpoint_scope": "Each endpoint_decompositions row uses a single allocation and its completed "
                          "arm conditionals across all strata and types. Distinct objectives can select "
                          "different allocations. Molecular-dependent rows require compatible shallow laws.",
        "scope": "Global fitted-model outer bounds and feasible inner endpoints. Witnesses are component-local "
                 "allocations in the reported fine-slot order; native rows, strata, and components conserve mass independently.",
    }
    return analysis
