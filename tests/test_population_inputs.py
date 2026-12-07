import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad
from scipy import sparse

from scdecode.population_inputs import run_population_anndata


REGISTRY = pd.DataFrame({
    "ortholog_id": ["gene", "size", "anchor"],
    "human": ["hGene", "hSize", "hAnchor"],
    "mouse": ["mGene", "mSize", "mAnchor"],
})


def _adata(species, rows):
    # Each fixture record describes measured UMI counts in one captured cell.
    obs = pd.DataFrame([x[:5] for x in rows],
                       columns=["donor_id", "condition", "age", "cell_type", "state"])
    obs.index = obs.index.astype(str)
    var = pd.DataFrame(index=REGISTRY[species].values)
    counts = sparse.csr_matrix([x[5:] for x in rows], dtype=int)
    return AnnData(X=counts, obs=obs, var=var)


def _fit(human, mouse, **kwargs):
    options = dict(depth=2, molecular_genes=["gene"], normalization_genes=["size"],
                   min_donors=2, confidence=None)
    return run_population_anndata(human, mouse, REGISTRY, **(options | kwargs))


def _age_cohort(species, young, old):
    rows = []
    for arm in (0, 1):
        for age, n_donors in ((20, young), (70, old)):
            # Identical response in both species. Its direction reverses with age.
            gene = 3 if not arm else (0 if age == 20 else 6)
            for unit in range(n_donors):
                donor = f"{arm}-{age}-{unit}"
                rows.extend([(donor, arm, age, "T", "s", gene, 6 - gene, 2)] * 3)
    return _adata(species, rows)


def test_common_age_target_eliminates_imbalance_but_retains_age_specific_responses():
    human = _age_cohort("human", 6, 2)
    mouse = _age_cohort("mouse", 2, 6)
    assert _fit(human, mouse)["mapping_bounds"]["molecular"][0] > 0.015
    target = [{"age": 0, "weight": 0.7}, {"age": 1, "weight": 0.3}]
    fit = _fit(human, mouse, covariates=["age"], covariate_breaks={"age": [40]}, target=target)
    for interval in fit["mapping_bounds"].values():
        np.testing.assert_allclose(interval, 0, atol=1e-14)
    assert [(d["age"], d["donors"], d["weight"]) for d in fit["design"]] == [
        (0, [6, 6, 2, 2], 0.7), (1, [2, 2, 6, 6], 0.3)
    ]
    # A true species difference in the older stratum survives standardization.
    mouse = mouse.copy()
    old_cases = (mouse.obs.age == 70) & (mouse.obs.condition == 1)
    mouse.X = mouse.X.toarray()
    mouse.X[old_cases, :2] = [3, 3]
    fit = _fit(human, mouse, covariates=["age"], covariate_breaks={"age": [40]}, target=target)
    young, old = fit["mappings"]["annotated"]["strata"]
    assert young["bounds"]["molecular"][0] == pytest.approx(0)
    assert old["bounds"]["molecular"][0] > 0.02
    assert fit["mapping_bounds"]["molecular"][0] == pytest.approx(0.3 * old["bounds"]["molecular"][0])


def test_joint_subtype_abundance_weights_donors_equally_with_backed_sparse_counts(tmp_path):
    rows = []
    for arm in (0, 1):
        rows.extend([(f"{arm}-deep", arm, 30, "T", "a", 2, 2, 1)] * 40)
        rows.append((f"{arm}-shallow", arm, 30, "T", "b", 0, 4, 1))
        rows.extend([(f"{arm}-shallow", arm, 30, "B", "c", 4, 0, 1)] * 4)
        # The low-depth cell has a known label and unobserved depth-two expression.
        rows.append((f"{arm}-shallow", arm, 30, "T", "b", 0, 1, 1))
    human, mouse = (_adata(s, rows) for s in ("human", "mouse"))
    path = tmp_path / "mouse.h5ad"
    mouse.write_h5ad(path)
    backed = read_h5ad(path, backed="r")
    try:
        fit = _fit(human, backed)
    finally:
        backed.file.close()
    assert fit["native_states"][0] == (("B", "c"), ("T", "a"), ("T", "b"))
    expected = np.broadcast_to([1/3, 0.5, 1/6], (4, 3))
    np.testing.assert_allclose(fit["mappings"]["annotated"]["strata"][0]["arm_state_mass"], expected)
    assert len(fit["qc"]) == 8
    assert sum(x["input_cells"] - x["eligible_cells"] for x in fit["qc"]) == 4
    shallow = [x for x in fit["donor_state_moments"] if x["state"] == "b"]
    assert len(shallow) == 4 and all(x["n_cells"] == 2 and x["n_eligible"] == 1 for x in shallow)


def test_inference_distinguishes_empty_registry_slot_from_undetected_state():
    human, mouse = (_age_cohort(s, 2, 2) for s in ("human", "mouse"))
    fit = _fit(human, mouse, state_levels={"T": ["s", "rare", "empty"]},
               bookkeeping_states=[("T", "empty")], confidence=0.9, split_repeats=2)
    inference = fit["mappings"]["annotated"]["inference"]
    assert inference["unresolved_states"] == [[1]]
    bounds = inference["response_bands"][0]["occupancy"]
    assert bounds["lower"][1] < 0 < bounds["upper"][1]
    assert bounds["lower"][2] == bounds["upper"][2] == 0
    with pytest.raises(ValueError, match="contains observed cells"):
        _fit(human, mouse, bookkeeping_states=[("T", "s")])


def _mapping_cohort(species):
    rows = []
    states = ("h1", "h2") if species == "human" else ("m1", "m2")
    for arm in (0, 1):
        for donor in ("discovery", f"{arm}-a", f"{arm}-b"):
            for i, state in enumerate(states):
                gene = 2 if not arm else (8 if i == 0 else 0)
                # Discovery states have tied conserved features. Estimation
                # states have distinct anchors to expose any leakage.
                anchor = 2 if donor == "discovery" else (100 + i if species == "human" else 1 + i)
                rows.extend([(donor, arm, 40, "T", state, gene, 4, anchor)] * 2)
    return _adata(species, rows)


def test_disjoint_native_labels_and_ambiguous_anchors_keep_discovery_donors_held_out():
    human, mouse = (_mapping_cohort(s) for s in ("human", "mouse"))
    units = [(s, "discovery") for s in ("human", "mouse")]
    native = {"human": {"T": ["h1", "h2"]}, "mouse": {"T": ["m1", "m2"]}}
    private = _fit(human, mouse, native_state_levels=native, discovery_units=units)
    assert private["mappings"]["annotated"]["column_sides"] == ("left", "left", "right", "right")
    assert private["mapping_bounds"]["molecular"][0] == 0 < private["mapping_bounds"]["molecular"][1]
    fit = _fit(human, mouse, native_state_levels=native, discovery_units=units,
               anchor_genes=["anchor"], anchor_options={"max_distance": 0})
    assert list(fit["mappings"]) == ["anchor_common"]
    calibration = fit["anchor_calibration"]
    np.testing.assert_allclose(calibration["centers"], 2 / 6)
    np.testing.assert_array_equal(calibration["discovery_donors_per_state"], [[1, 1], [1, 1]])
    assert not any(x["donor_id"] == "discovery" for x in fit["qc"])
    assert fit["design"][0]["donors"] == [2, 2, 2, 2]
    np.testing.assert_allclose(fit["mapping_bounds"]["molecular"], 0, atol=1e-15)
    refinement = fit["resolution_analysis"]["anchor_common"]
    lower, upper = refinement["fine_bounds"]["molecular"]
    assert lower == pytest.approx(0) and upper > 0.025
    gap = fit["occupancy_minus_molecular"]
    differences = [m["bounds"]["occupancy"][0] - m["bounds"]["molecular"][::-1]
                   for m in fit["mappings"].values()]
    np.testing.assert_allclose(gap["mapping_bounds"], [min(d[0] for d in differences),
                                                       max(d[1] for d in differences)])
    assert len(refinement["fine_slots"]) == 4 and refinement["ambiguous_common_columns"] == [0]
    with pytest.raises(ValueError, match="discovery_units"):
        _fit(human, mouse, anchor_genes=["anchor"], anchor_options={"max_distance": 0})


def test_common_domain_excludes_unsupported_strata_and_rejects_requested_extrapolation():
    human = _age_cohort("human", 3, 2)
    mouse = _age_cohort("mouse", 2, 1)
    fit = _fit(human, mouse, covariates=["age"])
    young, old = fit["design"]
    assert young["weight"] == 1 and old["weight"] == 0
    assert old["status"] == "insufficient_overlap" and old["donors"] == [2, 2, 1, 1]
    with pytest.raises(ValueError, match="lacks common donor support"):
        _fit(human, mouse, covariates=["age"], target=[{"age": 70, "weight": 1}])
    with pytest.raises(ValueError, match="No common covariate stratum"):
        _fit(human, mouse, covariates=["age"], min_donors=3)


def test_outcome_selected_dictionary_returns_point_estimates_and_explains_inference_status():
    human, mouse = (_age_cohort(s, 2, 2) for s in ("human", "mouse"))
    selected = _fit(human, mouse, confidence=0.95)
    assert selected["dictionary_source"] == "observed_annotations"
    assert selected["inference_status"]["status"] == "unavailable"
    assert "registered state levels" in selected["inference_status"]["reason"]
    assert selected["mappings"]["annotated"]["inference"] is None
    assert selected["mapping_bounds"]["total"] == pytest.approx([0, 0])
    assert "simultaneous_intervals" not in selected
    fixed = _fit(human, mouse, confidence=0.95, state_levels={"T": ["s"]})
    assert fixed["dictionary_source"] == "registered"
    assert fixed["inference_status"]["status"] == "available"
    assert fixed["simultaneous_intervals"]["total"][0] == 0


def test_discovery_dictionary_assigns_unexpected_heldout_types_and_states_to_private_labels():
    human, mouse = (_mapping_cohort(s) for s in ("human", "mouse"))
    units = [(s, "discovery") for s in ("human", "mouse")]
    mouse.obs.loc[mouse.obs.donor_id == "0-a", "state"] = "never_seen"
    mouse.obs.loc[mouse.obs.donor_id == "1-a", "cell_type"] = "new_lineage"
    fit = _fit(human, mouse, discovery_units=units, confidence=0.9, split_repeats=0)
    assert fit["inference_status"]["status"] == "available"
    assert fit["dictionary_source"] == "independent_discovery"
    axis = fit["native_states"][0]
    assert fit["native_states"][1] == axis
    assert ("T", "never_seen") not in axis and all(k != "new_lineage" for k, _ in axis)
    assert ("T", "__unresolved__") in axis and ("__unresolved_type__", "__unresolved__") in axis
    model = fit["mappings"]["annotated"]
    observed = [r for r in fit["donor_state_moments"] if r["species"] == "mouse"]
    assert {(r["cell_type"], r["state"]) for r in observed if r["donor_id"] in ("0-a", "1-a")} == {
        ("T", "__unresolved__"), ("__unresolved_type__", "__unresolved__")
    }
    np.testing.assert_allclose(model["strata"][0]["unmatched_arm_mass"], [0, 0, 0.5, 0.5])


def test_unresolved_bookkeeping_and_undetected_anchors_are_private_and_audited():
    human, mouse = (_mapping_cohort(s) for s in ("human", "mouse"))
    units = [(s, "discovery") for s in ("human", "mouse")]
    for adata in (human, mouse):
        adata.obs.iloc[0, adata.obs.columns.get_loc("state")] = "__unresolved__"
        adata.obs.loc[adata.obs.donor_id == "1-a", "state"] = "unseen_in_discovery"
    extra = ["__unresolved__", "unseen_in_discovery", "empty"]
    native = {"human": {"T": ["h1", "h2", *extra]}, "mouse": {"T": ["m1", "m2", *extra]}}
    fit = _fit(human, mouse, discovery_units=units, native_state_levels=native,
               bookkeeping_states=[("T", "empty")], anchor_genes=["anchor"], anchor_options={"max_distance": 0})
    assert list(fit["mappings"]) == ["anchor_common"]
    report = fit["anchor_calibration"]
    assert report["anchor_status_per_state"] == [
        ["eligible", "eligible", "unresolved_annotation", "no_discovery_profile", "bookkeeping_state"]
    ] * 2
    assert report["centers"][0][-2:] == [None, None]
    for model in fit["mappings"].values():
        assert (model["left_kernel"][2:] == 0).all() and (model["right_kernel"][2:] == 0).all()
        np.testing.assert_allclose(model["strata"][0]["unmatched_arm_mass"], [0, 0.5, 0, 0.5])


def test_no_usable_discovery_anchors_retains_disjoint_native_masses():
    human, mouse = (_mapping_cohort(s) for s in ("human", "mouse"))
    units = [(s, "discovery") for s in ("human", "mouse")]
    human.X = human.X.toarray()
    human.X[human.obs.donor_id == "discovery", 1:] = 0
    fit = _fit(human, mouse, discovery_units=units, anchor_genes=["anchor"],
               anchor_options={"max_distance": 0.1})
    model, = fit["mappings"].values()
    assert "shared" not in model["column_sides"]
    assert "no_discovery_profile" in fit["anchor_calibration"]["anchor_status_per_state"][0]
    np.testing.assert_allclose(model["strata"][0]["unmatched_arm_mass"], 1)


def _mixed_depth_cohort(species):
    rows = []
    for arm in (0, 1):
        for d in range(2):
            for state, depth in (("a", 4), ("a", 2 if arm and species == "human" else 4),
                                 ("b", 4), ("b", 4)):
                rows.append((f"{d}-{arm}", arm, 20, "T", state, 0, depth, 1))
    return _adata(species, rows)


def test_fixed_captured_population_avoids_50_to_33_percent_depth_selection_artifact():
    h, m = [_mixed_depth_cohort(s) for s in ("human", "mouse")]
    panels = [_fit(h, m, depth=d, state_levels={"T": ["a", "b"]}, cell_draws=8) for d in (2, 3)]
    # Conditioning all cells on panel depth would have reduced subtype a's
    # fraction to one out of three in human cases; actual captured fraction is one half.
    case = (h.obs.condition == 1).to_numpy()
    selected = case & (np.asarray(h.X[:, :2].sum(axis=1)).ravel() >= 3)
    assert (h.obs.state.to_numpy()[selected] == "a").mean() == pytest.approx(1/3)
    for result in panels:
        report = result["mappings"]["annotated"]["strata"][0]
        np.testing.assert_allclose(report["arm_state_mass"], .5)
        assert result["mapping_bounds"]["occupancy"] == pytest.approx([0, 0])
        assert all(item["occupancy_cells"] == 4 for item in result["qc"])
    shallow, deep = [fit["mappings"]["annotated"]["strata"][0] for fit in panels]
    np.testing.assert_array_equal(shallow["arm_missing_molecular_mass"], 0)
    assert deep["arm_missing_molecular_mass"][1, 0] == pytest.approx(.25)
    # Every shallow observation is reference-only. Its only compatible
    # three-transcript extension is also reference-only.
    assert deep["transported_conditional_free_fraction"][0][0] == pytest.approx(0)
    assert sum(deep["arm_conditional"][1][0]) == pytest.approx(1)
    assert deep["bounds"]["molecular"] == pytest.approx([0, 0])
    assert np.isfinite(panels[1]["mappings"]["annotated"]["conditional_cell_precision"]["endpoint_se"]["molecular"]).all()
    alternate = _fit(h, m, depth=3, molecular_genes=["anchor"])["mappings"]["annotated"]["strata"][0]
    np.testing.assert_array_equal(alternate["arm_missing_molecular_mass"], 0)
    np.testing.assert_allclose(alternate["arm_state_mass"], deep["arm_state_mass"])


def test_all_molecular_data_missing_retains_donor_support_and_yields_completion_bounds():
    h, m = [_mixed_depth_cohort(s) for s in ("human", "mouse")]
    for data in (h, m):
        # A captured zero-read cell provides neither a singleton nor a pair.
        data.X = sparse.csr_matrix(data.X.shape, dtype=int)
    result = _fit(h, m, depth=8, state_levels={"T": ["a", "b"]}, confidence=.9, split_repeats=2)
    assert result["design"][0]["donors"] == [2] * 4
    status = result["mappings"]["annotated"]["strata"][0]
    np.testing.assert_allclose(status["arm_state_mass"], .5)
    np.testing.assert_allclose(status["arm_missing_molecular_mass"], .5)
    np.testing.assert_array_equal(status["donors_with_state"], 2)
    np.testing.assert_array_equal(status["donors_with_measured_state"], 0)
    assert result["mapping_bounds"]["molecular"] == pytest.approx([0, 1])
    inference = result["mappings"]["annotated"]["inference"]
    assert inference["energy_intervals"]["molecular"] == pytest.approx([0, 1])
    assert inference["bias_reduced_energies"]["molecular"] is None
    assert inference["bias_reduced_energies"]["occupancy"] == pytest.approx(0)
    with pytest.raises(ValueError, match="contains observed cells"):
        _fit(h, m, depth=8, bookkeeping_states=[("T", "a")])


def test_predeclared_boolean_occupancy_qc_applies_to_backed_rows_and_dictionary(tmp_path):
    h, m = [_mixed_depth_cohort(s) for s in ("human", "mouse")]
    for data in (h, m):
        keep = np.arange(data.n_obs) % 4 != 0
        data.obs["image_pass"] = keep
        data.obs.loc[~keep, "state"] = "excluded_label"
    path = tmp_path / "qc.h5ad"
    m.write_h5ad(path)
    backed = read_h5ad(path, backed="r")
    try:
        result = _fit(h, backed, depth=3, occupancy_qc_column="image_pass")
    finally:
        backed.file.close()
    report = result["mappings"]["annotated"]["strata"][0]
    np.testing.assert_allclose(report["arm_state_mass"], np.tile([1/3, 2/3], (4, 1)))
    assert result["native_states"][0] == (("T", "a"), ("T", "b"))
    assert result["occupancy_selection"]["species"][1] == {"species": "mouse", "input_cells": 16, "occupancy_cells": 12}
    assert all(row["input_cells"] == 4 and row["occupancy_cells"] == 3 for row in result["qc"])
    h.obs["bad_qc"] = np.arange(h.n_obs) % 2
    with pytest.raises(ValueError, match="Boolean"):
        _fit(h, m, occupancy_qc_column="bad_qc")


def test_partial_coverage_completion_lower_and_upper_allow_arbitrary_fractions_on_both_sides():
    from scdecode.population import _completion_bounds
    from scipy.optimize import minimize

    u, v = np.array([0.63, 0.11, 0.03]), np.array([0.01, 0.55, 0.21])
    a, b = 1-u.sum(), 1-v.sum()
    def distance(x, y):
        return 0.5*np.square(np.sqrt(x)-np.sqrt(y)).sum()
    expected = minimize(lambda xy: distance(xy[:3], xy[3:]), np.r_[u + a/3, v + b/3],
                        bounds=[(x, 1) for x in np.r_[u, v]],
                        constraints=[{"type": "eq", "fun": lambda xy: xy[:3].sum()-1},
                                     {"type": "eq", "fun": lambda xy: xy[3:].sum()-1}],
                        tol=1e-12)
    assert expected.success
    upper = max(distance(u + e*a, v + f*b) for e in np.eye(3) for f in np.eye(3))
    np.testing.assert_allclose(_completion_bounds(u, v, a, b), [expected.fun, upper], atol=1e-8)
