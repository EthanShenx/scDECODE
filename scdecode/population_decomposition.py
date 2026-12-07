"""Quantitative reporting for the additive labelled-population Hellinger decomposition."""

import numpy as np

from .biological_sources import BIOLOGICAL_SOURCES as _BIO


# Keep the earlier depth-based partition as a separate diagnostic.
_DEPTH = ("molecular_mean", "molecular_second_order", "molecular_higher_order")
_LABELS = {
    "total": "Total discrepancy",
    "occupancy": "Occupancy",
    "type": "Cell-type occupancy",
    "within_type": "Subtype occupancy within type",
    "molecular": "Within-state molecular discrepancy",
    "molecular_location": "Mean expression",
    "molecular_variability": "Within-gene variability and shape",
    "molecular_dependence": "Gene–gene dependence (joint interactions)",
    "molecular_mean": "One-transcript discrimination",
    "molecular_second_order": "Added discrimination from a second transcript",
    "molecular_higher_order": "Added discrimination beyond two transcripts",
}
_CHILDREN = {
    "total": ("occupancy", "molecular"),
    "occupancy": ("type", "within_type"),
    "molecular": _BIO,
}
_PARENT = {child: parent for parent, children in _CHILDREN.items() for child in children}
_PARENT.update(dict.fromkeys(_DEPTH, "molecular"))


def _hierarchy(keys):
    return {**_CHILDREN, "molecular": _BIO if _BIO[0] in keys else _DEPTH}

# Vanishing floating-point differences between identical transported PMFs can
# produce squared distances of order 1e-32. Avoid dividing by numerical zero.
_ZERO_ENERGY = 1e-24


def _pair(value):
    return None if value is None else [float(value[0]), float(value[1])]


def _point(pair):
    if pair is None or not np.isclose(pair[0], pair[1], rtol=64 * np.finfo(float).eps, atol=0):
        return None
    return (pair[0] + pair[1]) / 2


def _union(pairs):
    if not pairs or any(pair is None for pair in pairs):
        return None
    return [min(pair[0] for pair in pairs), max(pair[1] for pair in pairs)]


def _intersect(a, b):
    low, high = max(a[0], b[0]), min(a[1], b[1])
    if low > high:
        # Addition order differs between the hierarchical and joint formulas.
        if low - high > 1e-13 * max(abs(low), abs(high), 1e-15):
            return None
        low, high = high, low
    return [low, high]


def _percentages(bounds):
    """Project each component/total ratio through the additive hierarchy of one map.

    Intersect each parent's interval with the possible sum of its children and
    propagate parent constraints back to the children. At fixed component x,
    the upper and lower attainable totals in this interval relaxation are found
    by adding sibling bounds along the path to the root. The smallest ratio
    uses the smallest feasible x and its greatest compatible total. The largest
    uses the largest x and its least compatible total. Each is monotone in x.
    """
    domains = {key: _pair(bounds[key]) for key in _LABELS if bounds.get(key) is not None}
    empty = {key: None for key in domains}
    if "total" not in domains:
        return empty
    complete = {p: cs for p, cs in _hierarchy(domains).items() if p in domains and all(c in domains for c in cs)}
    for parent, children in reversed(complete.items()):
        summed = [sum(domains[c][i] for c in children) for i in (0, 1)]
        domains[parent] = _intersect(domains[parent], summed)
        if domains[parent] is None:
            return empty
    if domains["total"][0] <= _ZERO_ENERGY:
        return empty
    for parent, children in complete.items():
        for c in children:
            others = [j for j in children if j != c]
            implied = [
                domains[parent][0] - sum(domains[j][1] for j in others),
                domains[parent][1] - sum(domains[j][0] for j in others),
            ]
            # Subtracting two large, nearly equal energies can erase an entire
            # small component. Use the parent scale for outward roundoff.
            rounding = 16 * np.finfo(float).eps * max(domains[parent][1], sum(domains[j][1] for j in others))
            domains[c] = _intersect(domains[c], [implied[0] - rounding, implied[1] + rounding])
            if domains[c] is None:
                return empty
    shares = {"total": [100.0, 100.0]}
    for key, (low, high) in domains.items():
        if key == "total":
            continue
        max_total, min_total, node = low, high, key
        while node != "total":
            parent = _PARENT[node]
            if parent not in complete:
                # A partial reporting family need not include all siblings. The
                # component and total intervals alone still give outer bounds.
                max_total, min_total = domains["total"][1], max(high, domains["total"][0])
                break
            siblings = [c for c in complete[parent] if c != node]
            max_total = min(domains[parent][1], max_total + sum(domains[c][1] for c in siblings))
            min_total = max(domains[parent][0], min_total + sum(domains[c][0] for c in siblings))
            node = parent
        ratios = np.clip([100 * low / max_total, 100 * high / min_total], 0.0, 100.0)
        shares[key] = [float(min(ratios)), float(max(ratios))]
    # Fine allocations and the direct donor region can also bind the gap G.
    # O/T = (1 + G/T)/2 and M/T = (1 - G/T)/2, within this same mapping.
    if bounds.get("occupancy_minus_molecular") is not None:
        ratios = [g / t for g in bounds["occupancy_minus_molecular"] for t in domains["total"]]
        left, right = max(0.0, 50 * (1 + min(ratios))), min(100.0, 50 * (1 + max(ratios)))
        for key, limits in (("occupancy", [left, right]), ("molecular", [100 - right, 100 - left])):
            if key in shares:
                rounding = 100 * 16 * np.finfo(float).eps
                shares[key] = _intersect(shares[key], [limits[0] - rounding, limits[1] + rounding])
    return shares


def _rows(fitted, finite=None, direct=None, depth=None, *, transcript_view=False):
    exclude = _BIO if transcript_view or _BIO[0] not in fitted else _DEPTH
    fitted = {k: v for k, v in fitted.items() if k not in exclude}
    missing = set(exclude) | {k for k, v in fitted.items() if v is None}
    finite = {k: v for k, v in (finite or {}).items() if k not in missing}
    direct = {k: v for k, v in (direct or {}).items() if k not in missing}
    fshare, cshare, dshare = map(_percentages, (fitted, finite, direct))
    rows = [
        {
            "key": k,
            "label": label,
            "parent": _PARENT.get(k),
            "estimate": _point(fitted[k]),
            "fitted_bounds": _pair(fitted[k]),
            "percent_of_total": _point(fshare.get(k)),
            "percent_of_total_bounds": fshare.get(k),
            "finite_sample_interval": _pair(finite.get(k)),
            "direct_interval": _pair(direct.get(k)),
            "finite_sample_percent_bounds": cshare.get(k),
            "direct_percent_bounds": dshare.get(k),
        }
        for k, label in _LABELS.items()
        if k in fitted
    ]
    required_depth = {"molecular_mean": 1, "molecular_second_order": 2, "molecular_higher_order": 3}
    for row in rows:
        minimum = required_depth.get(row["key"])
        outside = minimum is not None and depth is not None and depth < minimum
        row["component_status"] = "included" if row["fitted_bounds"] is not None else "unavailable"
        if outside:
            row["component_status"] = "outside_measured_depth"
            row["label"] += f" (outside depth {depth})"
    return rows


def _with_source_caps(intervals, fitted, report):
    """Carry a donor bound on molecular energy through a nonnegative partition."""
    if not intervals or _BIO[0] not in fitted or intervals.get("molecular") is None:
        return intervals
    depth, genes = report.get("depth"), report.get("n_scored_genes")
    lo, hi = intervals["molecular"]
    caps = {key: [0.0, hi] for key in _BIO}
    if depth == 1:
        caps.update(molecular_location=[lo, hi], molecular_variability=[0.0, 0.0],
                    molecular_dependence=[0.0, 0.0])
    if genes in (0, 1):
        caps["molecular_dependence"] = [0.0, 0.0]
    if genes == 0:
        caps = dict.fromkeys(_BIO, [0.0, 0.0])
    return {**caps, **intervals}


def _fine_donor_region(fine, common, regime, singleton):
    """Project the fine gap and inherited occupancy bounds from a single confidence event."""
    inherited = fine.get("fine_occupancy_confidence_lowers", {}).get(regime, {})
    gap_info = fine.get("fine_gap_confidence_intervals", {}).get(regime, {})
    common_occ = common.get("occupancy")
    if not inherited and not gap_info and common_occ is None:
        return {}, {}
    lower = inherited.get("lower", common_occ[0] if common_occ is not None else 0.0)
    parent = common.get("type")
    within = common.get("within_type")
    within_lower = within[0] if within is not None else 0.0
    if parent is not None:
        lower = max(lower, parent[0] + within_lower)
    # Ignore molecular constraints when the exact fine model has no verified completion.
    gap = (
        gap_info.get("interval", [-1.0, 1.0])
        if fine["fine_bounds"].get("molecular") is not None
        else [-1.0, 1.0]
    )
    g_low, g_high = gap
    o_low = max(0.0, lower, g_low)
    o_high = min(1.0, g_high if singleton else (1.0 + g_high) / 2)
    if o_low > o_high + 1e-12:
        # For inconsistent imported intervals, report only the inherited inequalities.
        o_low, o_high, g_low, g_high = min(1.0, max(0.0, lower)), 1.0, -1.0, 1.0
    else:
        o_low, o_high = min(o_low, o_high), max(o_low, o_high)
    if singleton:
        vertices = np.array([[o_low, 0.0], [o_high, 0.0]])
    else:
        # The lower M boundary is max(0,O-g_high) and the upper is min(1-O,O-g_low).
        # Their two kinks and the occupancy endpoints enumerate the polygon vertices.
        o = np.clip([o_low, o_high, g_high, (1.0 + g_low) / 2], o_low, o_high)
        vertices = np.column_stack(
            [
                np.tile(o, 2),
                np.r_[np.maximum(0.0, o - g_high), np.maximum(0.0, np.minimum(1.0 - o, o - g_low))],
            ]
        )
    occupancy, molecular = vertices.T
    total = occupancy + molecular
    energies = {
        k: [v.min(), v.max()]
        for k, v in zip(
            ("occupancy", "molecular", "total", "occupancy_minus_molecular"),
            (occupancy, molecular, total, occupancy - molecular),
            strict=True,
        )
    }
    if parent is not None:
        energies["type"] = parent
        energies["within_type"] = [max(0.0, within_lower, o_low - parent[1]), max(0.0, o_high - parent[0])]
    shares = {}
    if total.min() > _ZERO_ENERGY:
        # A linear-fractional objective on this positive-total polygon attains
        # each extremum at a vertex, so O/T and M/T retain their joint gap constraint.
        for k, vals in (("occupancy", occupancy), ("molecular", molecular)):
            fraction = np.clip(100 * vals / total, 0.0, 100.0)
            shares[k] = [float(fraction.min()), float(fraction.max())]
    return energies, shares


def _combine(by_map):
    rows = []
    for i, template in enumerate(next(iter(by_map.values()))):
        row = {k: template[k] for k in ("key", "label", "parent", "component_status")}
        for field in (
            "fitted_bounds",
            "percent_of_total_bounds",
            "finite_sample_interval",
            "direct_interval",
            "finite_sample_percent_bounds",
            "direct_percent_bounds",
        ):
            row[field] = _union([r[i][field] for r in by_map.values()])
        row.update(
            estimate=_point(row["fitted_bounds"]), percent_of_total=_point(row["percent_of_total_bounds"])
        )
        rows.append(row)
    return rows


def _energy(pair):
    return {"fitted_bounds": _pair(pair), "estimate": _point(pair)}


def _locations(mapping):
    strata = mapping.get("strata", [])
    labels = mapping.get("aligned_states", [])
    if not strata or not labels or "molecular_bounds_by_state" not in strata[0]:
        return [], []
    weights = np.asarray([s["weight"] for s in strata])
    mass = np.asarray([s["transported_mass"] for s in strata])
    occupancy = weights @ (0.5 * (np.sqrt(mass[:, 0]) - np.sqrt(mass[:, 1])) ** 2)
    molecular = np.einsum("k,ksb->sb", weights, [s["molecular_bounds_by_state"] for s in strata])
    biological = {
        key: np.einsum("k,ksb->sb", weights, [s["biological_bounds_by_state"][key] for s in strata])
        for key in strata[0].get("biological_bounds_by_state", {})
    }
    states, types = [], []
    for i, (label, o, m) in enumerate(zip(labels, occupancy, molecular, strict=True)):
        sides = [" + ".join(item["native_state"][1] for item in label[side]) for side in ("left", "right")]
        name = sides[0] if sides[0] == sides[1] else " ↔ ".join(v or "∅" for v in sides)
        states.append(
            {
                "state_index": i,
                "type": label["type"],
                "label": f"{label['type']} / {name}",
                "side": label["side"],
                "left": label["left"],
                "right": label["right"],
                "energies": {"occupancy": _energy([o, o]), "molecular": _energy(m), "total": _energy(o + m),
                             **{key: _energy(values[i]) for key, values in biological.items()}},
            }
        )
    counts = {}
    for row in states:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    for row in states:
        if counts[row["label"]] > 1:
            row["label"] += f" (aligned column {row['state_index'] + 1})"
    for kind in dict.fromkeys(mapping["types"]):
        local = [s["by_type"][kind] for s in strata]
        top, sub = [float(weights @ [q[key] for q in local]) for key in ("type", "within_type")]
        o = top + sub
        m = weights @ np.asarray([q["molecular_bounds"] for q in local])
        types.append(
            {
                "type": kind,
                "energies": {
                    "type": _energy([top, top]),
                    "within_type": _energy([sub, sub]),
                    "occupancy": _energy([o, o]),
                    "molecular": _energy(m),
                    "total": _energy(o + m),
                    **{key: _energy(values[np.asarray(mapping["types"]) == kind].sum(axis=0))
                       for key, values in biological.items()},
                },
            }
        )
    return types, states


def _type_change_interval(mapping, kind, species_index):
    """Project the simultaneous donor response bands to the common target."""
    inference = mapping.get("inference") or {}
    order = inference.get("type_order", [])
    bands = inference.get("response_bands", [])
    strata = mapping.get("strata", [])
    if kind not in order or not bands or len(bands) != len(strata):
        return None
    if any("species_response" not in band for band in bands):
        return None
    index = order.index(kind)
    weights = [s["weight"] for s in strata]
    responses = [band["species_response"][species_index]["type"] for band in bands]
    return [
        float(100 * np.dot(weights, [response[endpoint][index] for response in responses]))
        for endpoint in ("lower", "upper")
    ]


def _cell_type_response(report):
    """Signed changes in each species' donor-standardized captured cell fractions."""
    mappings = report.get("mappings", {})
    arms = report.get("arm_order", [])
    if not mappings or len(arms) != 4:
        return []
    first = next(iter(mappings.values()))
    strata = first.get("strata", [])
    if not strata or "types" not in first or any("arm_state_mass" not in s for s in strata):
        return []
    labels = np.asarray(first["types"])
    kinds = list(dict.fromkeys(first["types"]))
    if report.get("native_states"):
        registered = [{state[0] for state in states} for states in report["native_states"]]
        kinds = [kind for kind in kinds if all(kind in species_types for species_types in registered)]

    # All valid mappings preserve each parent type's total mass, including private
    # columns. Their simultaneous donor bounds may differ, so take the envelope.
    arm_percent = 100 * np.einsum("k,kas->as", [s["weight"] for s in strata],
                                  [s["arm_state_mass"] for s in strata])
    rows = []
    for kind in kinds:
        totals = arm_percent[:, labels == kind].sum(axis=1)
        for i, (species, _) in enumerate(arms[::2]):
            control, disease = totals.reshape(2, 2)[i]
            rows.append({
                "cell_type": kind,
                "species": species,
                "control_percent": float(control),
                "disease_percent": float(disease),
                "change_pp": float(disease - control),
                "finite_sample_interval_pp": _union([
                    _type_change_interval(mapping, kind, i) for mapping in mappings.values()
                ]),
            })
    return rows


def build_population_decomposition(report):
    """Summarize fitted contributions and distinct donor regions on their original H² scale."""
    maps = report.get("mappings", {})
    depth = report.get("depth")
    direct = report.get("direct_inference") or {}
    confidence = direct.get("confidence")
    grouped = {}
    rows_by_map = {}
    transcript_by_map = {}
    for name, mapping in maps.items():
        inference = mapping.get("inference") or {}
        confidence = inference.get("confidence", confidence)
        efficient = direct.get("mappings", {}).get(name, {})
        finite = inference.get("energy_intervals", {})
        fitted = mapping["bounds"]
        direct_intervals = efficient.get("intervals") or {}
        rows = _rows(fitted, finite, _with_source_caps(direct_intervals, fitted, report), depth)
        if _BIO[0] in fitted and _DEPTH[0] in fitted:
            transcript_by_map[name] = _rows(fitted, finite, direct_intervals, depth, transcript_view=True)
        by_type, by_state = _locations(mapping)
        statuses = {s.get("shallow_model_status", "not_recorded") for s in mapping.get("strata", [])}
        shallow = (
            "first_moment_relaxation"
            if "first_moment_relaxation" in statuses
            else "compatible"
            if "compatible" in statuses
            else "no_shallow_groups"
            if statuses == {"no_shallow_groups"}
            else "not_recorded"
        )
        grouped[name] = {
            "rows": rows,
            "by_type": by_type,
            "by_state": by_state,
            "shallow_model_status": shallow,
            "direct_status": efficient.get("status"),
            "finite_sample_method": inference.get("method"),
        }
        if name in transcript_by_map:
            grouped[name]["transcript_resolution_rows"] = transcript_by_map[name]
        fine = report.get("resolution_analysis", {}).get(name)
        if fine:
            optimization = fine.get("resolution_optimization", {})
            fixed = not fine.get("ambiguous_common_columns", [])
            donor_shares = {}
            if fixed:
                fine_finite = fine.get("fine_simultaneous_intervals", finite)
                fine_direct = efficient.get("intervals")
            else:
                singleton = any(
                    np.shape(s["arm_conditional_floor"])[-1] == 1
                    for s in mapping.get("strata", [])
                    if "arm_conditional_floor" in s
                )
                fine_finite, donor_shares["finite_sample_percent_bounds"] = _fine_donor_region(
                    fine, finite, "finite_sample", singleton
                )
                fine_direct, donor_shares["direct_percent_bounds"] = _fine_donor_region(
                    fine, efficient.get("intervals", {}), "direct", singleton
                )
            fine_fitted = fine["fine_bounds"]
            if fixed:
                fine_finite = {**(finite or {}), **(fine_finite or {})}
            fine_rows = _rows(fine_fitted, _with_source_caps(fine_finite, fine_fitted, report),
                              _with_source_caps(fine_direct, fine_fitted, report), depth)
            for row in fine_rows:
                field = row["key"]
                for destination, shares in donor_shares.items():
                    if row[destination] is not None and field in shares:
                        row[destination] = shares[field]
                if field in optimization.get("objectives", {}):
                    row["certificate_path"] = [
                        "resolution_analysis",
                        name,
                        "resolution_optimization",
                        "objectives",
                        field,
                    ]
            grouped[name].update(
                fine_rows=fine_rows,
                fine_optimization_status=optimization.get(
                    "decomposition_optimization_status", optimization.get("optimization_status")
                ),
                fine_bound_scope=fine.get("fine_bound_scope"),
                fine_objectives=list(optimization.get("objectives", {})),
                fine_donor_coverage={
                    family: entry["coverage"]
                    for family, entry in fine.get("fine_occupancy_confidence_lowers", {}).items()
                    if "coverage" in entry
                },
                fine_donor_interval_rule=(
                    "The fine and common partitions coincide and use the same donor intervals."
                    if fixed
                    else "Within each donor confidence family, refinements preserve type energy and can increase "
                    "subtype occupancy energy. Fine source intervals and percentages use the inherited lower "
                    "bounds, fine signed gap and unit total-energy cap."
                ),
            )
        rows_by_map[name] = rows
    if maps:
        summary_rows = _combine(rows_by_map)
    else:
        # Older compact exports can contain aggregate intervals without their
        # mapping-specific ingredients. Preserve the labeled intervals only.
        summary_rows = _rows(
            report["mapping_bounds"], report.get("simultaneous_intervals"), direct.get("intervals"), depth
        )
        for row in summary_rows:
            for field in (
                "percent_of_total",
                "percent_of_total_bounds",
                "finite_sample_percent_bounds",
                "direct_percent_bounds",
            ):
                row[field] = None
    keys = {row["key"] for row in summary_rows}
    biological = _BIO[0] in keys
    transcript_rows = _combine(transcript_by_map) if transcript_by_map else []
    if not maps and biological and _DEPTH[0] in report["mapping_bounds"]:
        transcript_rows = _rows(report["mapping_bounds"], report.get("simultaneous_intervals"),
                                direct.get("intervals"), depth, transcript_view=True)
        # Aggregated historical intervals lack the mapping-specific denominator.
        for row in transcript_rows:
            for field in ("percent_of_total", "percent_of_total_bounds", "finite_sample_percent_bounds",
                          "direct_percent_bounds"):
                row[field] = None
    return {
        "scale": "squared_hellinger",
        "molecular_partition": ("biological_score_projection" if biological else
                                "transcript_resolution" if _DEPTH[0] in keys else "aggregate_only"),
        "transcript_resolution_rows": transcript_rows,
        "biological_interval_scope": (
            "Source intervals use simultaneous donor constraints where available. Direct source bounds inherit "
            "the parent molecular interval and structural zeros. Fine bounds for ambiguous assignments can be outer bounds."
            if biological else None),
        "resolution": "common_or_fixed",
        "measurement_depth": depth,
        "confidence": confidence,
        "direct_coverage": direct.get("coverage"),
        "rows": summary_rows,
        "cell_type_response": _cell_type_response(report),
        "by_mapping": grouped,
        "identities": {p: list(cs) for p, cs in _hierarchy(keys).items() if set(cs) <= keys},
        "percent_denominator": "Total energy in the same mapping and uncertainty region. Shares are withheld when a compatible total can be zero or mapping-specific bounds are unavailable.",
        "percent_zero_tolerance": _ZERO_ENERGY,
        "bounds_scope": "Each row bounds one contribution. Percentages enforce nonnegative additive closure within each mapping before pooling ranges. Different endpoints can require different population completions or mappings.",
    }
