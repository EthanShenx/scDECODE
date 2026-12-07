"""Empirical thinning constraints for raw shallow UMI libraries."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scdecode.molecular_sampling import thinning_kernel
from scdecode.population_inputs import run_population_anndata
from scdecode.shallow import depth_completion


def _fit(left_sample, right_sample, *, depth=3, draws=0, confidence=None, donors=4):
    # The two transported endpoints mix identical donor laws (A1/B0 and B1/A0).
    datasets = []
    for side in (0, 1):
        rows = []
        counts = []
        for case in (0, 1):
            sample = left_sample if case != side else right_sample
            for donor in range(donors):
                rows.extend([(str(donor), case, "T", "s")] * len(sample))
                counts.extend(sample)
        obs = pd.DataFrame(rows, columns=["donor_id", "condition", "cell_type", "state"])
        obs.index = obs.index.astype(str)
        datasets.append(AnnData(np.array(counts), obs=obs, var=pd.DataFrame(index=["gene", "ref"])))
    orthologs = pd.DataFrame({k: ["gene", "ref"] for k in ("ortholog_id", "A", "B")})
    r = run_population_anndata(*datasets, orthologs, species=("A", "B"), state_levels={"T": ["s"]},
                               molecular_genes=["gene"], normalization_genes=["ref"], cell_draws=draws,
                               depth=depth, split_repeats=0, confidence=confidence)
    return r, r["mappings"]["annotated"]["strata"][0]


def test_two_target_vs_two_reference_transcripts_preserve_depth_one_discrepancy():
    for d in (2, 3, 5):
        r, info = _fit([[2, 0]], [[0, 2]], depth=d, draws=4)
        assert r["mapping_bounds"]["molecular_mean"] == pytest.approx([1., 1.])
        assert r["mapping_bounds"]["molecular"] == pytest.approx([1., 1.])
        assert r["mapping_bounds"]["occupancy"] == pytest.approx([0., 0.])
        assert r["mapping_bounds"]["molecular_higher_order"] == pytest.approx([0., 0.])
        assert info["transported_moments"]["left_minus_right"]["mean"] == [[1.]]
        assert np.all(np.isfinite(r["mappings"]["annotated"]["conditional_cell_precision"]["endpoint_se"]["molecular_mean"]))
    r, _ = _fit([[2, 0]], [[0, 2]], donors=100, confidence=.9)
    bands = r["mappings"]["annotated"]["inference"]["observed_shallow_depths"]["cumulative_molecular_intervals"]
    assert bands["1"][0] > 0 and bands["1"][1] == pytest.approx(1.)


def test_compatible_pair_mixture_bounds_deep_distance_and_retains_factorial_moments():
    r, info = _fit([[2, 0], [1, 1], [1, 1], [0, 2]], [[0, 2]], draws=4)
    d1 = 1-1/np.sqrt(2)
    for k, bounds in ((1, [d1, d1]), (2, [.5, .5]), (3, [.5, 1.])):
        assert info["depth_cumulative_bounds_by_state"][str(k)][0] == pytest.approx(bounds)
    assert r["mapping_bounds"]["molecular_second_order"] == pytest.approx([.5-d1, .5-d1])
    assert info["transported_moments"]["left"]["factorial_second"][0][0] == pytest.approx([.25])
    assert info["shallow_model_status"] == "compatible"
    for group in info["shallow_depth_groups"]:
        q = np.asarray(group["observed_subprobability"])
        deep = np.asarray(group["deep_witness"])
        np.testing.assert_allclose(deep @ thinning_kernel(r["outcomes"], 2), q, atol=1e-14)


def test_empirical_mixed_pairs_need_not_be_exchangeably_extendible():
    r, info = _fit([[1, 1]], [[0, 2]])
    assert info["shallow_model_status"] == "first_moment_relaxation"
    assert info["observed_depth_molecular_bounds"]["2"] == pytest.approx([1., 1.])
    assert r["mapping_bounds"]["molecular_mean"] == pytest.approx([1-1/np.sqrt(2)]*2)
    for group in info["shallow_depth_groups"]:
        if group["arm"] in (1, 2):
            assert group["status"] == "first_moment_relaxation"
            witness = np.asarray(group["deep_witness"])
            np.testing.assert_allclose(witness @ thinning_kernel(r["outcomes"], 1), [.5, .5])
            assert not np.allclose(witness @ thinning_kernel(r["outcomes"], 2), [0, 1, 0])


def test_depth_specific_cohorts_allow_expression_to_depend_on_measurement_depth():
    r, info = _fit([[1, 0], [0, 2], [3, 0], [0, 0]], [[0, 2], [0, 2], [0, 3], [0, 0]])
    left = [g for g in info["shallow_depth_groups"] if g["arm"] == 1]
    assert [(g["library_depth"], g["one_transcript_subprobability"]) for g in left] == [
        (1, [.25, 0.]), (2, [0., .25])]
    # Unknown expression from the zero-UMI cell still contributes occupancy.
    assert info["arm_missing_molecular_mass"][1, 0] == pytest.approx(.75)
    assert info["arm_conditional_free_fraction"][1, 0] == pytest.approx(.25)
    np.testing.assert_allclose(info["arm_state_mass"], 1.)
    assert r["mapping_bounds"]["molecular"][0] > 0


def test_nonbinary_complete_pair_histogram_matches_its_extension():
    from scdecode.molecular_sampling import transcript_law
    outcomes = transcript_law([[3, 0, 0]], [0, 1]).outcomes
    kernel = thinning_kernel(outcomes, 2)
    rng = np.random.default_rng(381)
    for _ in range(3):
        truth = .28*rng.dirichlet(np.ones(len(outcomes)))
        shallow = truth @ kernel
        fit = depth_completion(shallow, outcomes, 2)
        assert fit["status"] == "exact" and fit["witness"].sum() == pytest.approx(.28)
        np.testing.assert_allclose(fit["witness"] @ kernel, shallow)
        assert np.all(fit["lower"][3] <= truth + 1e-10)
        assert np.all(fit["upper"][3] >= truth - 1e-10)


def test_native_shallow_incompatibility_survives_pooling_to_common_label():
    from scdecode.correspondence import StateMapping
    from scdecode.molecular_sampling import transcript_law
    from scdecode.population import DonorPopulation, compare_donor_populations

    # Pooled the pair law is binomial(.5,2) and extendible; the first native
    # group's all-heterotypic pairs still have no depth-three extension.
    native_q = np.array([[0., .5, 0.], [.25, 0., .25]])
    obs = pd.DataFrame({"donor_id": range(4), "condition": [0, 0, 1, 1]})
    outcomes = transcript_law([[4, 0]], [0]).outcomes
    populations = [DonorPopulation(s, obs, (("T", "s"), ("T", "t")), np.zeros((4, 2, len(outcomes))),
                                   missing_mass=np.full((4, 2), .5),
                                   shallow_laws={2: np.repeat(native_q[None], 4, axis=0)})
                   for s in ("A", "B")]
    pooled = StateMapping("pooled", np.ones((2, 1)), np.ones((2, 1)), ("T",))
    r = compare_donor_populations(*populations, mappings=[pooled], outcomes=outcomes, confidence=None)
    info = r["mappings"]["pooled"]["strata"][0]
    assert r["shallow_depth_model"]["empirical_pair_constraints_feasible"] is False
    assert {g["native_state"][1] for g in info["shallow_depth_groups"] if g["status"] != "exact"} == {"s"}
    assert info["observed_depth_molecular_bounds"]["2"] == pytest.approx([0, 0])

def test_shallow_family_alone_can_resolve_deep_molecular_dominance():
    fit, _ = _fit([[2, 0]], [[0, 2]], donors=100, confidence=.95)
    unrestricted = fit["occupancy_minus_molecular"]["finite_sample_interval"]
    assert unrestricted[0] <= 0 <= unrestricted[1]
    result = fit["mappings"]["annotated"]["inference"]["observed_shallow_depths"]
    derived = result["implied_deep_contrast"]
    assert derived["depths_used"] == [1, 2] and derived["confidence"] == .95
    assert derived["ordering"] == "molecular" and derived["finite_sample"]
    assert derived["deep_molecular_lower"] == max(v[0] for v in result["cumulative_molecular_intervals"].values())
    lo, hi = derived["occupancy_minus_deep_molecular_interval"]
    assert lo == pytest.approx(-1.) and hi < 0
    np.testing.assert_allclose(hi, -derived["deep_molecular_lower"])


def test_nonextendible_pair_histogram_cannot_drive_relaxed_deep_source_decision():
    fit, _ = _fit([[1, 1]], [[0, 2]], donors=24, confidence=.95)
    result = fit["mappings"]["annotated"]["inference"]["observed_shallow_depths"]
    derived = result["implied_deep_contrast"]
    assert derived["depths_used"] == [1] and derived["empirical_pair_constraints_feasible"] is False
    assert derived["deep_molecular_lower"] == result["cumulative_molecular_intervals"]["1"][0]
