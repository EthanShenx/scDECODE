"""Source decisions over supplied correspondences and their anchor-supported refinements."""

import numpy as np


def _sign(interval):
    if interval is None:
        return None
    if interval[0] > 1e-12:
        return "occupancy"
    if interval[1] < -1e-12:
        return "molecular"
    return None


def _envelope(intervals):
    if any(interval is None for interval in intervals):
        return None
    return [min(float(interval[0]) for interval in intervals),
            max(float(interval[1]) for interval in intervals)]


def _refined_sensitivity(boxes, ambiguous, weights, single_outcome):
    """Enclose the fine gap for each exceptional-prevalence box before taking their union."""
    if not boxes:
        return None
    intervals = []
    for box in boxes:
        lower, upper = 0., 0.
        for w, stratum in zip(weights, box["strata"], strict=True):
            fixed = np.ones(len(stratum["gap_by_state"]), dtype=bool)
            fixed[ambiguous] = False
            fixed_gap = np.asarray(stratum["gap_by_state"])[fixed].sum(axis=0)
            occupancy_lo = np.asarray(stratum["occupancy_by_state"])[~fixed, 0].sum()
            mass = np.asarray(stratum["mean_mass_by_state"])
            # Pooling an ambiguous parent contracts occupancy. Its finer occupancy and
            # molecular terms together cannot exceed its mean transported mass.
            budget = min(mass[~fixed, 1].sum(), 1 - mass[fixed, 0].sum())
            low = occupancy_lo if single_outcome else 2 * occupancy_lo - budget
            lower += w * (fixed_gap[0] + low)
            upper += w * (fixed_gap[1] + budget)
        intervals.append(np.clip([lower, upper], -1., 1.).tolist())
    return _envelope(intervals)


def refinement_decision(result, weights, single_outcome):
    """Include the common grouping, each fine-edge graph, and every fixed candidate."""
    maps = result["mappings"]
    direct = result.get("direct_inference")
    rows = []
    for name, common in maps.items():
        occ, mol = (common["bounds"][k] for k in ("occupancy", "molecular"))
        record = {"mapping": name, "resolution": "common_or_fixed",
                  "fitted": [occ[0] - mol[1], occ[1] - mol[0]]}
        if direct:
            record.update(
                direct=direct["mappings"][name]["intervals"]["occupancy_minus_molecular"],
                finite_sample=direct["guarded_decision"]["finite_sample_intervals_by_mapping"][name],
                rare_donor=direct["rare_donor_sensitivity"]["gap_outer_intervals_by_mapping"][name],
            )
        rows.append(record)
        fine = result["resolution_analysis"].get(name)
        if fine is None:
            continue
        objective = fine["resolution_optimization"]["objectives"]["occupancy_minus_molecular"]
        refined = {"mapping": name, "resolution": "fine_edge_assignments", "fitted": objective["certified_range"]}
        if direct:
            sensitivity = direct["rare_donor_sensitivity"]
            ambiguous = fine["ambiguous_common_columns"]
            rare = (_refined_sensitivity(sensitivity["component_enclosures_by_mapping"][name], ambiguous,
                                         weights, single_outcome) if ambiguous else record["rare_donor"])
            bands = fine["fine_gap_confidence_intervals"]
            refined.update(direct=bands["direct"]["interval"], finite_sample=bands["finite_sample"]["interval"],
                           rare_donor=rare)
            fine["fine_rare_donor_gap_outer_interval"] = rare
        rows.append(refined)
    fitted = _envelope([r["fitted"] for r in rows])
    report = {"scope": "Each supplied fixed mapping, each anchor common grouping and all of its admissible fine-edge allocations.",
              "by_mapping_and_resolution": rows, "fitted_gap_outer_interval": fitted,
              "fitted_status": "bounded" if fitted is not None else "no_verified_completion",
              "fitted_dominant_source": _sign(fitted), "dominant_source": None,
              "status": "descriptive_only" if direct is None else "unresolved"}
    if direct:
        intervals = {k: _envelope([r[k] for r in rows]) for k in ("direct", "finite_sample", "rare_donor")}
        sign = _sign(fitted)
        if sign and all(_sign(interval) == sign for interval in intervals.values()):
            report.update(dominant_source=sign, status="certified")
        report.update(confidence=direct["confidence"], gap_intervals=intervals,
                      sign_error_control="simultaneous finite-sample donor region on the fixed graph and candidate mappings")
    return report
