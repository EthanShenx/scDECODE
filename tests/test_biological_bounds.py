"""Coverage and aggregation of the biological count-law projection."""

import numpy as np
import pandas as pd
import pytest

from scdecode.biological_bounds import COMPONENTS, biological_component_bounds
from scdecode.biological_sources import BIOLOGICAL_SOURCES, biological_molecular_sources
from scdecode.molecular_sampling import transcript_law
from scdecode.population import DonorPopulation, compare_donor_populations
from scdecode.shallow import _hellinger_boxes


def histograms(n_genes=2, depth=3):
    return transcript_law(np.full((1, n_genes + 1), depth), list(range(n_genes)), depth=depth).outcomes


def test_population_keeps_weighted_state_sources_and_donor_families():
    outcomes = histograms()
    rng = np.random.default_rng(72)
    states = (("T", "a"), ("T", "b"), ("U", "c"))
    obs = pd.DataFrame({"donor_id": np.arange(12), "condition": [0, 1] * 6,
                        "age": ["young"] * 6 + ["old"] * 6})
    pops = [DonorPopulation(name, obs, states, rng.dirichlet(np.ones(3*len(outcomes)), 12).reshape(12, 3, -1))
            for name in ("human", "mouse")]
    fit = compare_donor_populations(*pops, outcomes=outcomes, covariates=("age",),
        target=[{"age": "old", "weight": .8}, {"age": "young", "weight": .2}], split_repeats=2)
    assert fit["n_scored_genes"] == 2
    mapping = fit["mappings"]["annotated"]
    for row in mapping["strata"]:
        by_state = row["biological_bounds_by_state"]
        molecular = np.asarray(row["molecular_bounds_by_state"])
        np.testing.assert_allclose(sum(np.asarray(by_state[k]) for k in BIOLOGICAL_SOURCES), molecular)
        np.testing.assert_allclose(np.asarray(by_state["molecular_dispersion"]) + by_state["molecular_marginal_shape"],
                                   by_state["molecular_variability"])
        for i, kind in enumerate(("T", "U")):
            selected = np.array([s[0] == kind for s in states])
            for key in COMPONENTS:
                np.testing.assert_allclose(np.asarray(by_state[key])[selected].sum(0),
                                           row["by_type"][kind]["biological_bounds"][key])
    for key in COMPONENTS:
        truth = sum(r["weight"] * np.asarray(r["bounds"][key]) for r in mapping["strata"])
        assert mapping["bounds"][key] == pytest.approx(truth)
        low, high = fit["simultaneous_intervals"][key]
        assert low <= truth[0] <= truth[1] <= high
        assert mapping["inference"]["bias_reduced_energies"][key] is None


def test_partial_bounds_cover_feasible_molecular_completions_and_contract_on_positive_support():
    bins = histograms()
    rng = np.random.default_rng(400)
    a, b = rng.dirichlet(np.full(len(bins), 2), 2)
    for width in (.2, .02, 1e-9):
        boxes = [np.clip(x[None, :] + sign * width, 0, 1) for x in (a, b) for sign in (-1, 1)]
        full = _hellinger_boxes(*boxes)
        bounded = biological_component_bounds(*boxes, bins, full)
        # Mix in random histogram laws, respecting all coordinate bounds.
        p = (1-width)*a + width*rng.dirichlet(np.ones(len(bins)), 150)
        q = (1-width)*b + width*rng.dirichlet(np.ones(len(bins)), 150)
        computed = biological_molecular_sources(p, q, bins)
        for key in COMPONENTS:
            low, high = bounded[key][0]
            assert low - 1e-12 <= computed[key].min()
            assert high + 1e-12 >= computed[key].max()
            if width == 1e-9:
                assert high-low < 2e-6


def test_measured_means_survive_partial_extensions_and_absent_dependence():
    bins = histograms(n_genes=1)
    left_lo = np.zeros((2, len(bins)))
    hi = np.ones_like(left_lo)
    full = np.array([[0., 1.], [0., 1.]])
    left_mean = np.array([[.18, .82], [.42, .58]])
    right_mean = np.array([[.86, .14], [.42, .58]])
    mean_boxes = (left_mean, left_mean, right_mean, right_mean)
    bounded = biological_component_bounds(left_lo, hi, left_lo, hi, bins, full, mean_boxes)
    assert bounded["molecular_location"][0, 0] >= .5 * (.86-.18)**2 - 1e-12
    assert bounded["molecular_variability"][0, 1] <= 1-.5 * (.86-.18)**2 + 1e-12
    np.testing.assert_array_equal(bounded["molecular_location"][1], [0, 0])
    np.testing.assert_array_equal(bounded["molecular_dependence"], 0)
    depth_one = histograms(n_genes=2, depth=1)
    floor = np.zeros((2, len(depth_one)))
    result = biological_component_bounds(floor, 1-floor, floor, 1-floor, depth_one, full)
    np.testing.assert_array_equal(result["molecular_location"], full)
    for key in COMPONENTS[1:]:
        np.testing.assert_array_equal(result[key], 0)


def test_reference_only_histogram_keeps_zero_molecular_sources():
    obs = pd.DataFrame({"donor_id": [1, 2, 3, 4], "condition": [0, 0, 1, 1]})
    populations = [DonorPopulation(name, obs, (("T", "a"),), np.ones((4, 1, 1))) for name in ("A", "B")]
    fit = compare_donor_populations(*populations, outcomes=np.array([[3]]), split_repeats=0)
    assert fit["n_scored_genes"] == 0
    for key in BIOLOGICAL_SOURCES:
        np.testing.assert_array_equal(fit["mapping_bounds"][key], [0, 0])
        np.testing.assert_array_equal(fit["simultaneous_intervals"][key], [0, 0])
