"""End-to-end equivalence to the original CLI, independently of the shared kernels."""

from dataclasses import replace
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

import scdecode as scd
from scdecode.cli import fit_record, json_compatible

DEMO = Path(__file__).resolve().parents[1] / "examples/demo/config.json"
# Captured before refactoring with 'scdecode fit examples/demo/config.json'.
# Includes every vector for all five references and the original 99 bootstrap draws.
BASELINE = Path(__file__).parent / "fixtures/demo-pre-stepwise-fit.json.gz"


@pytest.fixture(scope="module")
def demo():
    inputs = scd.prepare_cross_species_inputs(DEMO)
    donors = scd.summarize_donor_state_profiles(inputs, scd.use_annotated_cell_states(inputs))
    profiles = scd.estimate_adjusted_condition_profiles(donors)
    metric = scd.fit_control_metric(donors, profiles)
    responses = scd.compute_species_disease_responses(profiles)
    transported = scd.transport_disease_responses(responses, scd.build_shared_control_reference(profiles))
    return inputs, donors, scd.decompose_response_discordance(transported, metric)


def assert_record_matches(actual, expected, key=""):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), key
        for name in expected:
            assert_record_matches(actual[name], expected[name], f"{key}/{name}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), key
        if expected and all(type(x) is float for x in expected):
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=2e-10, err_msg=key)
        else:
            for i, item in enumerate(expected):
                assert_record_matches(actual[i], item, f"{key}/{i}")
    elif type(expected) is float:
        assert actual == pytest.approx(expected, rel=1e-8, abs=2e-10), key
    else:
        assert actual == expected, key


def test_complete_demo_after_resuming_matches_previous_fit(demo, tmp_path):
    inputs, donors, balanced = demo
    # Resume each stage independently. This also exercises the golden comparison
    # on reloaded data without requiring any raw cell matrices at inference time.
    resumed = scd.load_checkpoint(scd.save_checkpoint(balanced, tmp_path / "fit.h5"))
    reloaded = scd.load_checkpoint(scd.save_checkpoint(donors, tmp_path / "donors.h5"))
    pd.testing.assert_frame_equal(reloaded.summaries.obs, donors.summaries.obs)
    for field in ("counts", "mean", "log_sd", "dependence"):
        np.testing.assert_array_equal(getattr(reloaded.summaries, field), getattr(donors.summaries, field))
    assert resumed.decomposition.metric is resumed.fit.metric
    assert not resumed.fit.metric.weights.flags.writeable
    multi = scd.evaluate_reference_sensitivity(resumed)
    assert resumed.decomposition is multi.fit.primary
    intervals = scd.bootstrap_donor_uncertainty(reloaded, multi)
    record = json_compatible(fit_record(multi.fit, intervals, vectors=True))
    record["qc"] = inputs.qc.to_dict("records")
    with gzip.open(BASELINE, "rt") as stream:
        assert_record_matches(record, json.load(stream))


def test_sensitivity_subset_and_reusing_weights(demo):
    _, donors, balanced = demo
    subset = scd.evaluate_reference_sensitivity(balanced, weights=[.25, .75, .25])
    assert list(subset.fit.reference_results) == [.25, .75]
    assert subset.weight == .25
    assert subset.decomposition.energy != balanced.decomposition.energy
    with pytest.raises(ValueError, match="balanced"):
        scd.bootstrap_donor_uncertainty(donors, subset)
    for weights in [(), (-.1,), (np.nan,)]:
        with pytest.raises(ValueError, match="weight"):
            scd.evaluate_reference_sensitivity(balanced, weights=weights)


def test_bad_checkpoint_write_preserves_previous_file(demo, tmp_path):
    _, donors, _ = demo
    path = scd.save_checkpoint(donors, tmp_path / "checkpoint.h5")
    with pytest.raises(TypeError, match="Unsupported checkpoint value"):
        scd.save_checkpoint(replace(donors, fit_options={"bad": object()}), path)
    assert scd.load_checkpoint(path).comparison == donors.comparison
    assert list(tmp_path.iterdir()) == [path]
    with h5py.File(path, "a") as handle:
        handle.attrs["version"] = 999
    with pytest.raises(ValueError, match="version"):
        scd.load_checkpoint(path)


def test_checkpoint_preserves_numeric_and_categorical_design(demo, tmp_path):
    _, donors, _ = demo
    obs = donors.summaries.obs.copy()
    obs["continuous"] = np.linspace(0.12345678912345678, 12345.67, len(obs))
    obs["stratum"] = pd.Categorical(["b", None] * (len(obs) // 2), categories=["b", "a"], ordered=True)
    obs["nullable"] = pd.Series(["control", pd.NA] * (len(obs) // 2), dtype="string")
    obs["age_delta"] = pd.to_timedelta(obs.index, unit="ns")
    obs["timestamp"] = pd.Timestamp("2020-01-01", tz="UTC") + obs["age_delta"]
    donors = replace(donors, summaries=replace(donors.summaries, obs=obs))
    path = scd.save_checkpoint(donors, tmp_path / "donors.h5")
    pd.testing.assert_frame_equal(scd.load_checkpoint(path).summaries.obs, obs, check_exact=True)


def test_stage_inputs_require_matching_physical_axes_and_donor_support(demo):
    _, donors, balanced = demo
    profiles = scd.estimate_adjusted_condition_profiles(donors)
    reordered = replace(donors, schema=replace(donors.schema, genes=donors.schema.genes[::-1]))
    with pytest.raises(ValueError, match="same ordered"):
        scd.fit_control_metric(reordered, profiles)
    with pytest.raises(ValueError, match="same ordered"):
        scd.bootstrap_donor_uncertainty(reordered, balanced)
    counts = donors.summaries.counts.copy()
    counts[0, 0] += 1
    other_donors = replace(donors, summaries=replace(donors.summaries, counts=counts))
    with pytest.raises(ValueError, match="used to fit"):
        scd.fit_control_metric(other_donors, profiles)
    with pytest.raises(ValueError, match="used to fit"):
        scd.bootstrap_donor_uncertainty(other_donors, scd.evaluate_reference_sensitivity(balanced))
    with pytest.raises(ValueError, match="two biological units"):
        scd.estimate_adjusted_condition_profiles(donors, min_donors=1)
