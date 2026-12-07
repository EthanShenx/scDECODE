import numpy as np
import pandas as pd

from experiments.population_validation import _dominance_across_refinements
from scdecode import DonorPopulation, StateMapping, anchor_state_mappings, compare_donor_populations


def test_overall_decision_requires_all_resolutions_and_donor_protection():
    report = _dominance_across_refinements()
    large = report["refinement_decision"]
    small = report["smaller_cohort"]["refinement_decision"]
    assert small["fitted_dominant_source"] == "occupancy"
    assert small["gap_intervals"]["finite_sample"][0] <= 0
    assert small["dominant_source"] is None
    assert large["dominant_source"] == "occupancy"
    assert all(bounds[0] > 0 for bounds in large["gap_intervals"].values())
    assert report["optimization"]["objectives"]["occupancy_minus_molecular"]["within_tolerance"]


def test_additional_fixed_map_can_remove_fitted_dominance_at_anchor_resolution():
    arm = np.repeat([0, 1], 2)
    obs = pd.DataFrame({"condition": arm, "donor_id": range(4)})
    states = (("T", "s"), ("T", "t"))
    pops = []
    for side, species in enumerate(("A", "B")):
        mass = np.where(arm == side, .05, .95)
        pops.append(DonorPopulation(species, obs, states, np.column_stack((mass, 1-mass))[:, :, None]))
    anchor, = anchor_state_mappings([[0], [1]], [[0], [1]], left_types=["T"]*2, right_types=["T"]*2,
                                    max_distance=0)
    reversed_labels = StateMapping("reversed", np.eye(2), np.eye(2)[::-1], ["T", "T"])
    fit = compare_donor_populations(*pops, mappings=[anchor, reversed_labels], confidence=None)
    report = fit["refinement_decision"]
    assert fit["resolution_analysis"][anchor.name]["resolution_optimization"]["fitted_dominant_source"] == "occupancy"
    assert abs(report["fitted_gap_outer_interval"][0]) < 1e-12
    assert report["fitted_dominant_source"] is None and report["dominant_source"] is None
    assert report["status"] == "descriptive_only"
    assert len(report["by_mapping_and_resolution"]) == 3
