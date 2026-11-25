import numpy as np
import pytest

from scdecode.states import fit_state_dictionary, state_occupancy


def _discovery(*, shared=True, types=("T",)):
    rows = []
    for cell_type in types:
        for species in ("human", "mouse"):
            for donor in range(3):
                for condition in (0, 1):
                    center = 2.0 if condition and (shared or species == "human") else 0.0
                    for offset in (-0.12, -0.06, 0.0, 0.06, 0.12):
                        rows.append((center + offset, species, condition, str(donor), cell_type))
    values, species, condition, donor, cell_type = zip(*rows)
    model = fit_state_dictionary(
        np.array(values)[:, None], species=species, condition=condition, donor=donor,
        cell_type=cell_type, healthy_prototypes=1, novel_prototypes=1
    )
    return model


def test_reciprocal_novel_states_have_frozen_lineage_specific_keys():
    model = _discovery(types=("T", "T::"))
    assert set(model.labels_by_type) == {"T", "T::"}
    assert set(model.labels_by_type["T"]).isdisjoint(model.labels_by_type["T::"])
    assert all(any("unresolved" in label for label in labels)
               for labels in model.labels_by_type.values())
    assignment = model.transform(
        np.array([[2.0], [2.0], [2.0], [20.0], [2.0]]),
        species=["human", "mouse", "human", "mouse", "mouse"],
        cell_type=["T", "T", "T::", "T", "unseen"]
    )
    assert assignment.labels[0] == assignment.labels[1]
    assert assignment.labels[1] != assignment.labels[2]
    assert model.status_by_label[assignment.labels[0]] == "novel_matched"
    assert list(assignment.status) == [
        "novel_matched", "novel_matched", "novel_matched", "unresolved", "unresolved"
    ]
    assert "unseen" not in model.labels_by_type


def test_unmatched_candidate_can_be_observed_in_other_species():
    model = _discovery(shared=False)
    assignment = model.transform(
        np.array([[2.0], [2.0], [0.0], [0.0]]),
        species=["human", "mouse", "human", "mouse"], cell_type=["T"] * 4
    )
    assert assignment.labels[0] == assignment.labels[1]
    assert list(assignment.status[:2]) == ["novel_unmatched", "novel_unmatched"]
    table = state_occupancy(
        assignment, species=["human", "mouse", "human", "mouse"],
        condition=[1, 1, 0, 0], donor=["a", "a", "b", "b"], cell_type=["T"] * 4
    )
    state = table[table.state == assignment.labels[0]]
    np.testing.assert_array_equal(
        state.loc[state.condition == 1, "occupancy"].to_numpy(), [1.0, 1.0]
    )
    controls = state[state.condition == 0]
    assert (controls.occupancy == 0).all()
    assert (controls.upper > 0.5).all()
    assert not controls.low_occupancy.any()


def test_occupancy_uses_equal_donor_weights_and_keeps_empty_arms():
    model = _discovery()
    features = np.concatenate([np.full(100, 2.0), np.zeros(3)])[:, None]
    assignment = model.transform(
        features, species=["human"] * len(features), cell_type=["T"] * len(features)
    )
    table = state_occupancy(
        assignment, species=["human"] * len(features), condition=[1] * len(features),
        donor=["a"] * 100 + ["b"] * 3, cell_type=["T"] * len(features)
    )
    state = table[table.state == assignment.labels[0]]
    measured = state[(state.species == "human") & (state.condition == 1)].iloc[0]
    assert measured.occupancy == pytest.approx(0.5)
    assert measured.donors == 2
    assert measured.detecting_donors == 1
    assert state.loc[state.species == "mouse", "occupancy"].isna().all()
    assert not state.loc[state.species == "mouse", "low_occupancy"].any()


def test_dictionary_rejects_missing_condition_labels():
    model = _discovery()
    with pytest.raises(ValueError, match="width"):
        model.transform(np.array([[1.0, 2.0]]), species=["human"], cell_type=["T"])
    assignment = model.transform(np.array([[0.0]]), species=["human"], cell_type=["T"])
    with pytest.raises(ValueError, match="condition"):
        state_occupancy(assignment, species=["human"], condition=[None], donor=["a"],
                        cell_type=["T"])


def _fit_profiles(profiles, **options):
    features, species, condition, donors = [], [], [], []
    for (name, arm), panel in profiles.items():
        for donor in range(4):
            features.extend(panel)
            species.extend([name] * len(panel))
            condition.extend([arm] * len(panel))
            donors.extend([str(donor)] * len(panel))
    return fit_state_dictionary(
        np.asarray(features), species=species, condition=condition, donor=donors,
        cell_type=["T"] * len(features), healthy_prototypes=1, novel_prototypes=1, **options
    )


def test_stationary_rare_tail_stays_unresolved():
    baseline = [[x] for x in [-0.2, 0.0, 0.2] * 20 + [2.0]]
    model = _fit_profiles(
        {(name, arm): baseline for name in ("human", "mouse") for arm in (0, 1)},
        novelty_quantile=0.975,
    )
    assert not any(status.startswith("novel") for status in model.status_by_label.values())
    assigned = model.transform(np.array([[0.0], [2.0]]), species=["human", "human"],
                               cell_type=["T", "T"])
    assert assigned.status.tolist() == ["healthy_matched", "unresolved"]
    assert len(assigned.labels) == 2


def test_shift_into_other_species_healthy_region_does_not_imply_novelty():
    left = [[x] for x in (-0.1, 0.0, 0.1)]
    right = [[x] for x in (1.9, 2.0, 2.1)]
    model = _fit_profiles({
        ("human", 0): left, ("human", 1): right,
        ("mouse", 0): right, ("mouse", 1): right,
    })
    assigned = model.transform(np.array([[2.0], [2.0]]), species=["human", "mouse"],
                               cell_type=["T", "T"])
    assert assigned.status.tolist() == ["healthy_unmatched", "healthy_unmatched"]
    assert assigned.labels[0] == assigned.labels[1]


def test_novel_reference_guard_is_stable_under_axis_unit_changes():
    baseline = np.array([[-0.2, 0.0], [0.0, 0.0], [0.2, 0.0]])
    case = np.concatenate((baseline, np.array([[2.0, 1.0], [2.1, 1.0]])))
    profiles = {(name, arm): baseline if arm == 0 else case
                for name in ("human", "mouse") for arm in (0, 1)}
    multiplier = np.array([1e-10, 20000.0])
    shift = np.array([2e-10, -40000.0])
    original = _fit_profiles(profiles)
    scaled = _fit_profiles({key: values * multiplier + shift for key, values in profiles.items()})
    probes = np.array([[0.0, 0.0], [2.05, 1.0], [12.0, 5.0]])
    labels = dict(species=["human", "mouse", "human"], cell_type=["T", "T", "T"])
    observed = original.transform(probes, **labels)
    converted = scaled.transform(probes * multiplier + shift, **labels)
    assert observed.status.tolist() == ["healthy_matched", "novel_matched", "unresolved"]
    np.testing.assert_array_equal(observed.labels, converted.labels)
