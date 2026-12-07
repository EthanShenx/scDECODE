import numpy as np
import pandas as pd
import pytest

from scdecode import DonorPopulation, compare_donor_populations
from scdecode.correspondence import (
    StateMapping,
    anchor_state_mappings,
    identity_state_mapping,
    summarize_mapping_bounds,
)


def test_fractional_kernels_preserve_joint_mass_and_expose_unmatched_labels():
    mapping = StateMapping("partial", [[0.2, 0.3], [0.4, 0.6]], [[0.7, 0.1]],
                           ("immune", "immune"))
    left = np.array([[0.25, 0], [0.25, 0.5]])
    right = np.array([[[0.6, 0.4]], [[0.3, 0.7]]])
    a, b, types = mapping.align(left, right, left_types=["immune"] * 2, right_types=["immune"])
    assert types == ("immune",) * 4
    assert mapping.column_sides == ("shared", "shared", "left", "right")
    np.testing.assert_allclose(a, [[0.15, 0.2], [0.225, 0.3], [0.125, 0], [0, 0]])
    np.testing.assert_allclose(b[0], [[0.42, 0.28], [0.06, 0.04], [0, 0], [0.12, 0.08]])
    np.testing.assert_allclose(a.sum(axis=-2), left.sum(axis=-2))
    np.testing.assert_allclose(b.sum(axis=-2), right.sum(axis=-2))
    with pytest.raises(ValueError, match="between parent"):
        mapping.align(left, right, left_types=["wrong", "immune"], right_types=["immune"])


def test_annotated_identity_keeps_private_states_separate_under_reordered_labels():
    left = [("B", "a"), ("T", "a"), ("T", "T::unresolved"), ("B", "left")]
    right = [("T", "a"), ("B", "a"), ("T", "T::unresolved"), ("B", "right")]
    mapping = identity_state_mapping(left, right)
    a, b, types = mapping.align(np.eye(4) / 4, np.eye(4) / 4,
                                left_types=[s[0] for s in left], right_types=[s[0] for s in right])
    assert types == ("B", "T", "T", "B", "T", "B")
    assert mapping.column_sides == ("shared", "shared", "left", "left", "right", "right")
    np.testing.assert_array_equal(a[:2], b[[1, 0]])
    assert (a[-2:] == 0).all() and (b[2:4] == 0).all()
    assert (a[2:4].sum(axis=1) == 0.25).all() and (b[4:].sum(axis=1) == 0.25).all()
    excluded = identity_state_mapping(left, right, unmatched_states=[("T", "a")])
    assert excluded.column_sides.count("shared") == 1


def test_pipeline_unresolved_identifiers_and_failed_prototype_matches_stay_private():
    states = [("B", "__unresolved__"), ("__unresolved_type__", "other"),
              ("T", "T::healthy_unmatched::0.0"), ("T", "T::novel_unmatched::1.0"),
              ("T", "T::healthy_shared::0")]
    mapping = identity_state_mapping(states, states)
    assert mapping.column_sides == ("shared",) + ("left",) * 4 + ("right",) * 4
    assert mapping.left[-1, 0] == 1 and np.all(mapping.left[:-1] == 0)


def test_tied_anchors_pool_to_one_common_component_even_for_large_graphs():
    family = anchor_state_mappings(np.zeros((20, 1)), np.zeros((18, 1)), left_types=["T"] * 20,
                                  right_types=["T"] * 18, max_distance=0, max_maps=1)
    mapping, = family
    np.testing.assert_array_equal(mapping.left, np.ones((20, 1)))
    np.testing.assert_array_equal(mapping.right, np.ones((18, 1)))
    assert len(mapping.edges) == 360


def test_anchors_respect_types_distance_and_split_tolerance():
    kwargs = dict(left_types=["B", "T", "T"], right_types=["T", "T"], max_distance=2)
    anchors = ([[0], [1], [10]], [[1], [1.5]])
    mapping, = anchor_state_mappings(*anchors, **kwargs, tie_tolerance=0)
    assert mapping.column_sides == ("shared", "left", "left", "right")
    pooled, = anchor_state_mappings(*anchors, **kwargs, tie_tolerance=0.5)
    np.testing.assert_array_equal(pooled.left[1], [1.])
    np.testing.assert_array_equal(pooled.right, [[1.], [1.]])
    assert pooled.column_sides == ("shared", "left", "left")
    assert pooled.edges == ((1, 0), (1, 1))
    uncertain, = anchor_state_mappings(*anchors, **kwargs, tie_tolerance=0, allow_unmatched=True)
    assert uncertain.allow_unmatched
    assert uncertain.edges == mapping.edges
    with pytest.raises(ValueError, match="positive integer"):
        anchor_state_mappings(*anchors, **kwargs, max_maps=0)


def test_all_private_states_and_validation():
    left = [("B", "x")]
    right = [("T", "x")]
    mapping = identity_state_mapping(left, right)
    a, b, _ = mapping.align([[1]], [[1]], left_types=["B"], right_types=["T"])
    assert not (a * b).any()
    for kernel in ([[-0.1]], [[1.1]], [[np.nan]]):
        with pytest.raises(ValueError, match="kernel"):
            StateMapping("bad", kernel, [[1]], ["T"])
    with pytest.raises(ValueError, match="counterpart"):
        StateMapping("bad", [[1]], [[0]], ["T"])
    with pytest.raises(ValueError, match="alphabet"):
        mapping.align([[1]], [[1, 0]], left_types=["B"], right_types=["T"])
    with pytest.raises(ValueError, match="unique"):
        identity_state_mapping(left * 2, right)
    with pytest.raises(ValueError, match="nonempty set"):
        summarize_mapping_bounds({"a": {"abundance": 0}, "b": {"molecular": 1}})
    with pytest.raises(ValueError, match="Finite point"):
        summarize_mapping_bounds({"a": {"abundance": np.nan}})


def test_mixed_points_and_partial_ranges_report_all_endpoint_witnesses():
    summary = summarize_mapping_bounds({
        "first": {"molecular": 0.1, "occupancy": [0.3, 0.4]},
        "second": {"molecular": [0.1, 0.7], "occupancy": 0.4},
        "third": {"molecular": [0.2, 0.7], "occupancy": [0.25, 0.35]},
    })
    assert summary["molecular"] == {"lower": 0.1, "upper": 0.7, "lower_mappings": ["first", "second"],
                                    "upper_mappings": ["second", "third"], "resolved": False}
    assert summary["occupancy"]["lower_mappings"] == ["third"]
    assert summary["occupancy"]["upper_mappings"] == ["first", "second"]
    for invalid in ([0.5, 0.3], [0.1, np.nan], [0.1, 0.2, 0.3], [[0.1, 0.2]]):
        with pytest.raises(ValueError, match="ordered endpoint pairs"):
            summarize_mapping_bounds({"bad": {"molecular": invalid}})


@pytest.mark.parametrize("equal_conditional_response", [False, True])
def test_public_joint_hellinger_closure_species_reversal_and_bijective_recoding(equal_conditional_response):
    states = (("T", "a"), ("T", "b"), ("B", "c"))
    mass = np.array([[5, 4, 7], [6, 5, 5], [3, 9, 4], [7, 5, 4]]) / 16
    a0 = np.array([[3, 2, 1, 2], [2, 2, 3, 1], [2, 1, 2, 3]]) / 8
    b0 = np.array([[1, 3, 2, 2], [1, 2, 1, 4], [4, 1, 2, 1]]) / 8
    common_response = np.array([1, -1, 0, 0]) / 8
    a1, b1 = a0 + common_response, b0 + common_response
    if not equal_conditional_response:
        b1[0] += np.array([0, 1, -1, 0]) / 8
    conditional = np.array([a0, a1, b0, b1])
    raw = mass[:, :, None] * conditional
    donors = pd.DataFrame({"donor_id": ["d1", "d2", "d1", "d2"], "condition": [0, 0, 1, 1]})
    maps = [identity_state_mapping(states, states),
            StateMapping("partial", [[1, 0], [0, 1], [0, 0]], [[1, 0], [0, 1], [0, 0]], ["T", "T"])]

    def evaluate(order, reverse=False):
        populations = [DonorPopulation(name, donors, states, np.repeat(arms[:, :, order], 2, axis=0))
                       for name, arms in zip(("A", "B"), (raw[:2], raw[2:]))]
        if reverse:
            populations.reverse()
        return compare_donor_populations(*populations, mappings=maps, confidence=None)

    fit = evaluate([0, 1, 2, 3])
    reference = fit["mappings"]["annotated"]["bounds"]
    pa, pb = (mass[1] + mass[2]) / 2, (mass[3] + mass[0]) / 2
    fa, fb = (a1 + b0) / 2, (b1 + a0) / 2
    expected_h2 = 0.5 * np.sum((np.sqrt(pa[:, None] * fa) - np.sqrt(pb[:, None] * fb)) ** 2)
    np.testing.assert_allclose(reference["total"], expected_h2)
    np.testing.assert_allclose(reference["occupancy"] + reference["molecular"], reference["total"])
    np.testing.assert_allclose(reference["type"] + reference["within_type"], reference["occupancy"])
    assert reference["occupancy"][0] > 0 and reference["within_type"][0] > 0
    if equal_conditional_response:
        np.testing.assert_allclose(reference["molecular"], 0, atol=1e-15)
    else:
        assert reference["molecular"][0] > 0
    for source, endpoints in fit["mapping_bounds"].items():
        for i, which in enumerate(("lower", "upper")):
            assert fit["mapping_witnesses"][source][which] == [
                name for name, report in fit["mappings"].items() if report["bounds"][source][i] == endpoints[i]
            ]
    for transformed in (evaluate([3, 1, 0, 2]), evaluate([0, 1, 2, 3], reverse=True)):
        for source, interval in fit["mapping_bounds"].items():
            np.testing.assert_allclose(transformed["mapping_bounds"][source], interval, atol=1e-15)
        for name in fit["mappings"]:
            for source, interval in fit["mappings"][name]["bounds"].items():
                np.testing.assert_allclose(transformed["mappings"][name]["bounds"][source], interval, atol=1e-15)
