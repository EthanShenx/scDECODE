from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import read_h5ad

from scdecode.pipeline import (
    UNRESOLVED_STATE,
    assign_cell_states,
    fit_cell_state_dictionary,
    prepare_cross_species_inputs,
    split_discovery_and_estimation_donors,
    summarize_donor_state_profiles,
    use_annotated_cell_states,
)
from test_pipeline import REGISTRY, _datasets, _fit_args


def test_fixed_states_qc_and_normalization_can_be_reused(tmp_path):
    human, mouse = _datasets()
    # Mixed input vintages can use the new and original annotation column names.
    human.obs.rename(columns={"state": "subtype"}, inplace=True)
    mouse.obs.loc["2", "state"] = "unknown"
    mouse.X[4, 2] = 0
    mouse_path = tmp_path / "mouse.h5ad"
    mouse.write_h5ad(mouse_path)
    backed = read_h5ad(mouse_path, backed="r")
    try:
        inputs = prepare_cross_species_inputs(human, backed, REGISTRY, **_fit_args())
        states = use_annotated_cell_states(inputs, state_levels={"keratinocyte": ["basal"]})
        second_assignment = use_annotated_cell_states(inputs)
        assert states.cell_obs[1].loc["2", "state"] == UNRESOLVED_STATE
        assert second_assignment.cell_obs[1].loc["2", "state"] == "unknown"
        assert inputs.cell_obs[1].loc["2", "state"] == "unknown"
        assert "4" not in inputs.cell_obs[1].index
        assert inputs.qc.excluded_zero_depth.sum() == 1
        donors = summarize_donor_state_profiles(inputs, states)
        normalized = states.normalized_molecular_features()
    finally:
        backed.file.close()

    # Compute expected molecular values directly from raw counts in retained-cell order.
    expected = []
    for adata in (human, mouse):
        raw = adata.X.toarray()
        retained = raw[raw[:, 2] > 0]
        expected.append(np.log1p(1000.0 * retained[:, :2] / retained[:, 2, None]))
    np.testing.assert_allclose(normalized, np.concatenate(expected))
    assert donors.discovery_summaries is None
    assert donors.summaries.counts.sum() == len(normalized)
    # Frozen values from the original donor summarizer on this held-constant fixture.
    np.testing.assert_array_equal(donors.summaries.counts[0], [8, 0, 0])
    np.testing.assert_allclose(donors.summaries.mean[0, 0], [6.54222794, 6.77103012])
    np.testing.assert_allclose(donors.summaries.log_sd[0, 0], [-1.87372810, -1.28616150])
    np.testing.assert_allclose(donors.summaries.dependence[0, 0], [0.43394703])


def test_configuration_relative_paths_can_be_reopened_for_later_steps():
    config = Path(__file__).resolve().parents[1] / "examples/demo/config.json"
    inputs = prepare_cross_species_inputs(config)
    states = use_annotated_cell_states(inputs)
    first = summarize_donor_state_profiles(inputs, states)
    second = summarize_donor_state_profiles(inputs, states)
    assert first.species == ("Species A", "Species B")
    assert first.min_donors == 8
    assert first.bootstrap_draws == 99 and first.bootstrap_seed == 1729
    assert first.comparison == "Synthetic disease response"
    for field in ("counts", "mean", "log_sd", "dependence"):
        np.testing.assert_array_equal(getattr(first.summaries, field), getattr(second.summaries, field))
    pd.testing.assert_frame_equal(first.summaries.obs, second.summaries.obs)


def test_dictionary_and_whole_donor_split_are_independent_stages():
    human, mouse = _datasets(donors=4, discovery_cases=True)
    for adata in (human, mouse):
        # The same biological units contribute both arms.
        adata.obs["donor_id"] = adata.obs.donor_id.str[-1]
        del adata.obs["state"]
    train = {(species, donor) for species in ("human", "mouse") for donor in ("0", "1")}
    kwargs = dict(_fit_args(), anchor_genes=["anchor"], min_donors=2)
    original = prepare_cross_species_inputs(human, mouse, REGISTRY, **kwargs)
    assert original.discovery_masks is None
    with pytest.raises(ValueError, match="discovery units"):
        fit_cell_state_dictionary(original)
    inputs = split_discovery_and_estimation_donors(original, train)
    model = fit_cell_state_dictionary(inputs)
    states = assign_cell_states(inputs, model)
    first = summarize_donor_state_profiles(inputs, states)
    assert set(first.summaries.obs.donor_id) == {"2", "3"}
    assert set(first.discovery_summaries.obs.donor_id) == {"0", "1"}
    assert first.summaries.counts.sum() == first.discovery_summaries.counts.sum() == 64
    assert first.schema.flat_states == states.schema.flat_states
    with pytest.raises(ValueError, match="prepared inputs"):
        summarize_donor_state_profiles(original, states)

    # Apply the existing dictionary to new cells; the held-out novel anchor does
    # not change trained prototypes, allowed states or assignments of prior cells.
    human.X[-1, 3] = 100
    changed = prepare_cross_species_inputs(human, mouse, REGISTRY, discovery_units=train, **kwargs)
    projected = assign_cell_states(changed, model)
    assert projected.cell_obs[0].state.iloc[-1].endswith("::unresolved")
    assert projected.schema == states.schema
    pd.testing.assert_frame_equal(states.cell_obs[0].iloc[:-1], projected.cell_obs[0].iloc[:-1])
    mismatched = prepare_cross_species_inputs(human, mouse, REGISTRY, normalization_depth=123, **kwargs)
    with pytest.raises(ValueError, match="normalization settings"):
        assign_cell_states(mismatched, model)


@pytest.mark.parametrize("transport, retain_edge, energy, interval", [
    ("absolute", True, 0.36407127147589935, [0.08680059696173181, 0.8320120866661757]),
    ("logratio", False, 0.39700804207137413, [0.09495273235238519, 0.9063563061548029]),
])
def test_learned_discovery_fit_and_bootstrap_match_original(transport, retain_edge, energy, interval):
    """Golden point estimates and bootstrap intervals from the pre-deconstruction workflow."""
    import scdecode as sd
    from scipy import sparse

    human, mouse = _datasets(donors=8, discovery_cases=True)
    for i, adata in enumerate((human, mouse)):
        adata.obs["donor_id"] = adata.obs.donor_id.str[-1]
        donor = adata.obs.donor_id.astype(int).to_numpy()
        disease = adata.obs.condition.to_numpy()
        cell = np.arange(adata.n_obs) % 8
        counts = adata.X.toarray()
        counts[:, 0] += (donor % 3) * (cell % 2) + disease * (donor + i) % 3
        counts[:, 1] += (donor >= 3) + i * ((cell + donor) % 3)
        adata.X = sparse.csr_matrix(counts)
    discovery = {(species, str(donor)) for species in ("human", "mouse") for donor in (0, 1, 2)}
    options = {**_fit_args(), "learn_states": True, "min_donors": 2,
               "anchor_genes": ["anchor"], "discovery_units": discovery}
    options["fit_options"] = {
        "references": (.25, .5, 1.), "transport": transport,
        "metric_options": {"edge_mask": [retain_edge], "scale_floor": .23,
                           "family_weights": {"occupancy": .4, "mean": .55}},
    }
    inputs = prepare_cross_species_inputs(human, mouse, REGISTRY, **options)
    states = assign_cell_states(inputs, fit_cell_state_dictionary(inputs))
    donors = summarize_donor_state_profiles(inputs, states)
    profiles = sd.estimate_adjusted_condition_profiles(donors)
    assert profiles.fixed_controls is not None
    assert not np.allclose(profiles.fixed_controls["human"].mean, profiles.controls["human"].mean)
    metric = sd.fit_control_metric(donors, profiles)
    assert metric.edge_mask == (retain_edge,)
    responses = sd.compute_species_disease_responses(profiles)
    reference = sd.build_shared_control_reference(profiles)
    comparison = sd.decompose_response_discordance(sd.transport_disease_responses(responses, reference), metric)
    sensitivity = sd.evaluate_reference_sensitivity(comparison)
    assert tuple(sensitivity.fit.reference_results) == (.25, .5, 1.)
    np.testing.assert_allclose(sensitivity.decomposition.energy, energy, rtol=1e-10)
    uncertainty = sd.bootstrap_donor_uncertainty(
        donors, sensitivity, iterations=8, seed=19, inference_min=2, allow_boundary=True,
    )
    assert uncertainty.status == "boundary_descriptive"
    assert uncertainty.successful_draws == uncertainty.attempted_draws == len(uncertainty.seeds) == 8
    np.testing.assert_allclose(uncertainty.confidence["energy"], interval, rtol=1e-10)


def test_preparation_rejects_unknown_fit_options():
    opts = _fit_args()
    opts["fit_options"] = {"transprot": "logratio"}
    with pytest.raises(ValueError, match="transprot"):
        prepare_cross_species_inputs(*_datasets(), REGISTRY, **opts)


def test_estimation_with_externally_frozen_metric_and_reference_controls():
    import scdecode as sd
    from scdecode.pipeline import run_moment_anndata

    human, mouse = _datasets()
    opts = _fit_args()
    opts["fit_options"] = {"metric_options": {"scale_floor": .5, "edge_mask": [False]}}
    training = run_moment_anndata(human, mouse, REGISTRY, **opts).fit
    mouse.X[:, 0] = mouse.X[:, 0] * 2
    opts["fit_options"] = {
        "metric": training.metric, "fixed_controls": training.controls,
        "references": (0., .5, 1.), "transport": "absolute",
    }
    inputs = prepare_cross_species_inputs(human, mouse, REGISTRY, **opts)
    donors = summarize_donor_state_profiles(inputs, use_annotated_cell_states(inputs))
    profiles = sd.estimate_adjusted_condition_profiles(donors)
    assert profiles.fixed_controls is training.controls
    metric = sd.fit_control_metric(donors, profiles)
    assert metric is training.metric
    responses = sd.compute_species_disease_responses(profiles)
    stepwise = sd.evaluate_reference_sensitivity(responses, metric).fit
    original = run_moment_anndata(human, mouse, REGISTRY, **opts).fit
    for weight, result in original.reference_results.items():
        np.testing.assert_array_equal(result.delta, stepwise.reference_results[weight].delta)
