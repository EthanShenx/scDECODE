"""Plotting contracts for partially identified Hellinger terms and their locations."""
from pathlib import Path

from scdecode.viz_data import adapt_saved_result


def _component(key, parent, value, **fields):
    return {"key": key, "label": key, "parent": parent, "estimate": value,
            "fitted_bounds": None if value is None else [value, value], **fields}


def test_plot_tables_preserve_bounded_shares_distinct_donor_families_and_mapping_rows():
    a = _component("type", "occupancy", 0.1, percent_of_total=None, percent_of_total_bounds=[20., 40.],
                   finite_sample_interval=[0., .5], direct_interval=[.05, .3],
                   finite_sample_percent_bounds=None, direct_percent_bounds=[6., 80.])
    rows = [_component("total", None, None, fitted_bounds=[.25, .5]),
            _component("occupancy", "total", .1), a, _component("within_type", "occupancy", 0.),
            _component("molecular", "total", None, fitted_bounds=[.15, .4])]
    fit = {"method": "labelled_population_hellinger", "decomposition": {
        "confidence": .95, "rows": rows, "by_mapping": {
            "unsplit": {"rows": rows}, "anchored": {"rows": rows, "fine_rows": rows},
        }}}
    tables = adapt_saved_result(fit, Path("fit.json"))["tables"]
    original = tables["population_components"]
    assert len(original) == len(rows)
    assert {r["key"] for r in original if r["is_leaf"]} == {"type", "within_type", "molecular"}
    assert {r["leaf_count"] for r in original} == {3}
    type_row = next(r for r in original if r["source"] == "type")
    assert (type_row["share"], type_row["share_low"], type_row["share_high"]) == (None, 20., 40.)
    assert (type_row["finite_sample_low"], type_row["direct_low"]) == (0., .05)
    assert (type_row["finite_sample_share_low"], type_row["direct_share_low"]) == (None, 6.)
    scopes = [(r["mapping"], r["resolution"]) for r in tables["population_mapping_components"]]
    assert set(scopes) == {("unsplit", "common"), ("anchored", "common"), ("anchored", "fine")}
    assert all(scopes.count(scope) == len(rows) for scope in scopes)


def test_location_rows_use_joint_occupancy_in_states_and_recorded_expression_resolution():
    molecular = ["molecular_location", "molecular_variability", "molecular_dependence"]
    rows = [_component("total", None, .5), _component("occupancy", "total", .1),
            _component("type", "occupancy", .1), _component("within_type", "occupancy", 0.),
            _component("molecular", "total", .4),
            *[_component(k, "molecular", None) for k in molecular]]
    energies = {r["key"]: {"estimate": r["estimate"], "fitted_bounds": r["fitted_bounds"]} for r in rows}
    energies[molecular[1]] = {"estimate": None, "fitted_bounds": [.01, .3]}
    energies["molecular_dispersion"] = {"estimate": .2, "fitted_bounds": [.2, .2]}
    state = {"type": "Parent", "state_index": 0, "label": "Parent / A ↔ B", "energies": energies}
    legacy = {**state, "energies": {k: energies[k] for k in ("occupancy", "molecular", "total")}}
    fit = {"method": "labelled_population_hellinger", "decomposition": {"rows": rows, "by_mapping": {
        "resolved": {"rows": rows, "by_type": [{"type": "Parent", "energies": energies}], "by_state": [state]},
        "earlier": {"rows": rows, "by_state": [legacy]},
    }}}
    loc = adapt_saved_result(fit, Path("fit.json"))["tables"]["population_locations"]
    assert {r["source"] for r in loc if r["level"] == "type"} == {"type", "within_type", *molecular}
    states = [r for r in loc if r["level"] == "state"]
    assert {r["source"] for r in states if r["mapping"] == "resolved"} == {"occupancy", *molecular}
    assert {r["source"] for r in states if r["mapping"] == "earlier"} == {"occupancy", "molecular"}
    assert {r["state"] for r in states} == {"A ↔ B"}
    assert {r["state_label"] for r in states} == {"Parent / A ↔ B"}
    bounded = next(r for r in loc if r["source"] == molecular[1])
    assert (bounded["estimate"], bounded["fitted_low"], bounded["fitted_high"]) == (None, .01, .3)
