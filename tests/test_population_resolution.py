import numpy as np
import pandas as pd
import pytest

from scdecode import DonorPopulation, anchor_state_mappings, compare_donor_populations


def _population(name, types, arms, missing=None):
    states = tuple((kind, str(i)) for i, kind in enumerate(types))
    metadata = pd.DataFrame({"condition": [0, 0, 1, 1], "donor_id": ["d0", "d1", "d0", "d1"]})
    return DonorPopulation(name, metadata, states, np.repeat(arms, 2, axis=0),
                           missing_mass=None if missing is None else np.repeat(missing, 2, axis=0))


def test_coarse_to_fine_reversal_is_unidentified_and_two_admissible_worlds_are_constructed():
    left = _population("A", ["T"], np.ones((2, 1, 1)))
    right = _population("B", ["T", "T"], np.array([[[.9], [.1]], [[.1], [.9]]]))
    maps = anchor_state_mappings([[0]], [[0], [0]], left_types=["T"], right_types=["T", "T"],
                                 max_distance=0)
    fit = compare_donor_populations(left, right, mappings=maps, confidence=None)
    np.testing.assert_allclose(fit["mapping_bounds"]["occupancy"], [0, 0])
    report = fit["resolution_analysis"]["anchor_common"]
    equal = report["allocation_witnesses"]["equal_incident"]
    matching = report["allocation_witnesses"]["same_condition_partner"]
    np.testing.assert_allclose(equal["bounds"]["occupancy"], 0.083484861008832)
    np.testing.assert_allclose(matching["bounds"]["total"], 0)
    np.testing.assert_allclose(matching["arm_state_mass_by_stratum"][0][:2], [[.9, .1], [.1, .9]])
    # The largest attainable occupancy difference here puts all mass of the
    # coarse case on label 0 and all mass of the coarse control on label 1.
    expected_upper = 1 - 2 * np.sqrt(.95 * .05)
    np.testing.assert_allclose(report["fine_bounds"]["occupancy"], [0, expected_upper])
    np.testing.assert_allclose(report["fine_bounds"]["molecular"], 0)
    np.testing.assert_allclose(report["fine_minus_common"]["occupancy"], [0, expected_upper])
    np.testing.assert_allclose(report["fine_minus_common"]["occupancy_minus_molecular"], [0, expected_upper])
    assert report["ambiguous_common_columns"] == [0]


def test_slight_centroid_asymmetry_retains_both_radius_compatible_partners_by_default():
    options = dict(left_types=["T"], right_types=["T", "T", "B"], max_distance=.1)
    anchors = ([[0]], [[.034], [.03401], [0]])
    grouped, = anchor_state_mappings(*anchors, **options)
    assert grouped.edges == ((0, 0), (0, 1))
    assert grouped.tie_tolerance is None and grouped.max_distance == .1
    strict, = anchor_state_mappings(*anchors, **options, tie_tolerance=0)
    assert strict.edges == ((0, 0),)
    slack, = anchor_state_mappings(*anchors, **options, tie_tolerance=1e-4)
    assert slack.edges == grouped.edges


def test_transitive_groups_keep_mandatory_private_and_distinct_type_contributions():
    # L0 -- R0 -- L1 -- R1 form a connected component, including L0 and R1
    # which lack a direct edge. Another T pair and a B-only state stay separate.
    groups = anchor_state_mappings([[0], [1], [8], [0]], [[0], [2], [8]],
                                   left_types=["T", "T", "T", "B"], right_types=["T"] * 3,
                                   max_distance=1, tie_tolerance=1)
    m, = groups
    assert m.edges == ((0, 0), (1, 0), (1, 1), (2, 2))
    np.testing.assert_array_equal(m.left, [[1, 0], [1, 0], [0, 1], [0, 0]])
    np.testing.assert_array_equal(m.right, [[1, 0], [1, 0], [0, 1]])
    assert m.column_sides == ("shared", "shared", "left")
    a = _population("A", ["T", "T", "T", "B"],
                    np.array([[.25, .25, .25, .25], [.05, .05, .35, .55]])[:, :, None])
    b = _population("B", ["T"] * 3, np.array([[.25, .25, .5], [.25, .25, .5]])[:, :, None])
    fit = compare_donor_populations(a, b, mappings=groups, confidence=None)
    report = fit["resolution_analysis"]["anchor_common"]
    assert report["ambiguous_common_columns"] == [0]
    assert report["fine_bounds"]["occupancy"][0] >= fit["mapping_bounds"]["occupancy"][0] - 1e-14 > 0
    np.testing.assert_allclose(report["fine_bounds"]["type"], fit["mapping_bounds"]["type"])
    # Parent grouping has no support for a direct L0 -- R1 fine comparison.
    assert not any(e["left_state"] == 0 and e["right_state"] == 1 for e in report["fine_slots"])


@pytest.mark.parametrize("optional_private", [False, True])
def test_conservation_and_containment_for_random_arm_and_atom_specific_allocations(optional_private):
    rng = np.random.default_rng(7181)
    n = 3
    # The third atomic column is state mass below the molecular depth cutoff.
    arms = [rng.dirichlet(np.ones(n * 3)).reshape(n, 3) for _ in range(4)]
    mapping = anchor_state_mappings(
        [[0], [1], [5]], [[0], [2], [5]], left_types=["T"] * 3, right_types=["T"] * 3,
        max_distance=1, tie_tolerance=1, allow_unmatched=optional_private)
    cohorts = [_population(name, ["T"] * n, np.stack(side)[:, :, :-1], np.stack(side)[:, :, -1])
               for name, side in zip(("A", "B"), (arms[:2], arms[2:]))]
    fit = compare_donor_populations(*cohorts, mappings=mapping, confidence=None)
    report = fit["resolution_analysis"]["anchor_common"]
    slots = report["fine_slots"]
    for _ in range(12):
        assigned = []
        for j, arm in enumerate(arms):
            native_key = "left_state" if j < 2 else "right_state"
            fine = np.zeros((len(slots), 3))
            for i, row in enumerate(arm):
                indices = [e for e, label in enumerate(slots) if label[native_key] == i]
                allocation = rng.dirichlet(np.ones(len(indices)), size=3).T
                fine[indices] = allocation * row
                np.testing.assert_allclose(fine[indices].sum(axis=0), row)
            assigned.append(fine)
        # Treat these fully allocated native laws as fixed labels and compare
        # through the public estimator, including its missing-expression bounds.
        fine_cohorts = [_population(name, ["T"] * len(slots), np.stack(side)[:, :, :-1], np.stack(side)[:, :, -1])
                        for name, side in zip(("A", "B"), (assigned[:2], assigned[2:]))]
        fine_fit = compare_donor_populations(*fine_cohorts, confidence=None)
        intervals = dict(fine_fit["mapping_bounds"])
        intervals["occupancy_minus_molecular"] = fine_fit["occupancy_minus_molecular"]["mapping_bounds"]
        for source, (lo, hi) in intervals.items():
            outer = report["fine_bounds"][source]
            assert outer[0] - 1e-12 <= lo <= hi <= outer[1] + 1e-12
        # Compare the same completed atoms at both resolutions. Keeping each
        # completion coupled checks the sign of the gap movement interval.
        completed = np.stack(assigned)[:, :, :-1].copy()
        fraction = rng.uniform(size=completed.shape[:2])
        completed += (np.stack(assigned)[:, :, -1, None]
                      * np.stack((fraction, 1 - fraction), axis=-1))
        parent = [x["common_column"] for x in slots]
        common = np.stack([completed[:, np.array(parent) == c].sum(axis=1) for c in sorted(set(parent))], axis=1)
        gaps = []
        for joint in (completed, common):
            sides = [_population(name, ["T"] * joint.shape[1], side)
                     for name, side in zip(("A", "B"), (joint[:2], joint[2:]))]
            gaps.append(compare_donor_populations(*sides, confidence=None)["occupancy_minus_molecular"]["mapping_bounds"][0])
        movement = report["fine_minus_common"]["occupancy_minus_molecular"]
        assert movement[0] - 1e-12 <= gaps[0] - gaps[1] <= movement[1] + 1e-12


def test_unique_anchors_have_exactly_the_fixed_joint_analysis_at_fine_resolution():
    types = ["T", "T"]
    states = np.array([[[.2, .1], [.4, .3]], [[.3, .3], [.2, .2]]])
    left = _population("A", types, states)
    right = _population("B", types, states[::-1])
    maps = anchor_state_mappings([[0], [5]], [[0], [5]], left_types=types, right_types=types, max_distance=0)
    fit = compare_donor_populations(left, right, mappings=maps, confidence=None)
    report = fit["resolution_analysis"]["anchor_common"]
    assert report["ambiguous_common_columns"] == []
    for key, limits in fit["mapping_bounds"].items():
        np.testing.assert_allclose(report["fine_bounds"][key], limits)


@pytest.mark.parametrize("variable_pairs", [False, True])
def test_coarse_occupancy_confidence_lower_applies_to_every_finer_assignment(variable_pairs):
    obs = pd.DataFrame({"donor_id": np.tile(np.arange(128), 2), "condition": np.repeat([0, 1], 128)})
    arms = obs.condition.to_numpy()
    a = np.where(arms, .95, .05)
    b = np.where(arms, .05, .95)
    if variable_pairs:
        donor_effect = np.tile(np.linspace(-.015, .015, 128), 2)
        a += donor_effect * np.where(arms, 1., .3)
        b += donor_effect * np.where(arms, .5, 1.)
    left = DonorPopulation("A", obs, (("T", "coarse"), ("B", "b")),
                           np.stack([a, 1-a], axis=1)[:, :, None])
    right = DonorPopulation("B", obs, (("T", "a"), ("T", "b"), ("B", "s")),
                            np.stack([b / 2, b / 2, 1-b], axis=1)[:, :, None])
    maps = anchor_state_mappings([[0], [4]], [[0], [0], [4]], left_types=["T", "B"],
                                 right_types=["T", "T", "B"], max_distance=0)
    fit = compare_donor_populations(left, right, mappings=maps, split_repeats=0, confidence=.95)
    report = fit["resolution_analysis"]["anchor_common"]
    assert report["fine_occupancy_confidence_level"] == .95
    assert report["fine_occupancy_confidence_method"] == fit["mappings"]["anchor_common"]["inference"]["method"]
    assert report["fine_occupancy_confidence_lower"] == fit["simultaneous_intervals"]["occupancy"][0] > 0
    inherited = report["fine_occupancy_confidence_lowers"]
    assert inherited["finite_sample"]["lower"] == report["fine_occupancy_confidence_lower"]
    assert inherited["direct"]["lower"] == fit["direct_inference"]["intervals"]["occupancy"][0] > 0
    assert inherited["direct"]["coverage"] == (
        "pointwise_asymptotic_with_finite_sample_mass_protection" if variable_pairs else "finite_sample")
    gaps = report["fine_gap_confidence_intervals"]
    for regime in ("finite_sample", "direct"):
        assert gaps[regime]["interval"][0] >= inherited[regime]["lower"] - 1e-14
        assert gaps[regime]["dominant_source"] == "occupancy"


def test_common_source_ranking_is_not_automatically_inherited_by_ambiguous_fine_states():
    n = 256
    obs = pd.DataFrame({"donor_id": np.tile(np.arange(n), 2), "condition": np.repeat([0, 1], n)})
    arm = obs.condition.to_numpy()
    shift = np.tile(np.linspace(-.02, .02, n), 2)
    a = np.where(arm, .67, .33) + shift
    b = np.where(arm, .33, .67) + shift / 3
    profile = np.array([.45, .55])
    left = DonorPopulation("A", obs, (("T", "one"), ("B", "common")),
                           np.stack([a, 1-a], axis=1)[:, :, None] * profile)
    right = DonorPopulation("B", obs, (("T", "a"), ("T", "b"), ("B", "common")),
                            np.stack([.4*b, .6*b, 1-b], axis=1)[:, :, None] * profile)
    maps = anchor_state_mappings([[0], [1]], [[0], [0], [1]], left_types=["T", "B"],
                                 right_types=["T", "T", "B"], max_distance=0)
    fit = compare_donor_populations(left, right, mappings=maps, split_repeats=0)
    assert fit["direct_inference"]["intervals"]["occupancy_minus_molecular"][0] > 0
    report = fit["resolution_analysis"]["anchor_common"]
    gap = report["fine_gap_confidence_intervals"]["direct"]
    assert gap["dominant_source"] is None and gap["interval"][0] < 0 < gap["interval"][1]
    np.testing.assert_allclose(gap["interval"][0], 2 * report["fine_occupancy_confidence_lowers"]["direct"]["lower"] - 1)
    finite = report["fine_gap_confidence_intervals"]["finite_sample"]
    assert finite["interval"][0] > 2 * report["fine_occupancy_confidence_lower"] - 1
    assert finite["interval"][1] < 1


def test_exact_resolution_reports_the_same_donor_gap_at_either_resolution():
    states = np.array([[[.2, .1], [.4, .3]], [[.3, .3], [.2, .2]]])
    left = _population("A", ["T", "T"], states)
    right = _population("B", ["T", "T"], states[::-1])
    maps = anchor_state_mappings([[0], [1]], [[0], [1]], left_types=["T", "T"],
                                 right_types=["T", "T"], max_distance=0)
    fit = compare_donor_populations(left, right, mappings=maps, split_repeats=0)
    gaps = fit["resolution_analysis"]["anchor_common"]["fine_gap_confidence_intervals"]
    common = fit["occupancy_minus_molecular"]
    np.testing.assert_allclose(gaps["finite_sample"]["interval"], common["finite_sample_interval"])
    np.testing.assert_allclose(gaps["direct"]["interval"], common["direct_interval"])
