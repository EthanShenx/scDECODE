from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from experiments.validation import _panel_cells
from scdecode import pl
from scdecode.analysis import (
    build_shared_control_reference, compute_species_disease_responses,
    decompose_response_discordance, estimate_adjusted_condition_profiles,
    fit_control_metric, transport_disease_responses,
)
from scdecode.core import SOURCES, Schema
from scdecode.downstream import (
    assess_gene_panel_stability, attribute_discordance_to_genes, compute_cell_state_embedding,
    compute_gene_panel_frontier, evaluate_gene_panel_coverage, evaluate_heldout_reporter_reconstruction,
    select_minimum_gene_panel, summarize_cell_type_composition,
)
from scdecode.estimate import fit
from scdecode.panels import direct_attribution, evaluate_panel, panel_frontier, solve_panel
from scdecode.pipeline import (
    prepare_cross_species_inputs, split_discovery_and_estimation_donors,
    summarize_donor_state_profiles, use_annotated_cell_states,
)
from scdecode.reporters import split_aliquots
from scdecode.viz import PLOTS

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo" / "config.json"


@pytest.fixture(scope="module")
def analysis():
    inputs = prepare_cross_species_inputs(DEMO)
    states = use_annotated_cell_states(inputs)
    donors = summarize_donor_state_profiles(inputs, states)
    profiles = estimate_adjusted_condition_profiles(donors)
    metric = fit_control_metric(donors, profiles)
    responses = compute_species_disease_responses(profiles)
    transported = transport_disease_responses(responses, build_shared_control_reference(profiles))
    return states, donors, decompose_response_discordance(transported, metric)


def test_composition_matches_captured_fractions_before_fitting(analysis):
    _, profiles, _ = analysis
    frame = summarize_cell_type_composition(profiles)
    assert set(frame.comparison) == {profiles.comparison}
    assert set(frame.level) == {"type"}
    by_donor = frame.query("view == 'donor'")
    groups = ["species", "condition", "cell_type"]
    means = by_donor.groupby(groups).fraction.mean().sort_index()
    expected = frame.query("view == 'group'").set_index(groups).fraction.sort_index()
    pd.testing.assert_series_equal(means, expected)
    assert np.allclose(by_donor.groupby(["species", "condition", "donor"]).fraction.sum(), 1.0)
    pd.testing.assert_frame_equal(
        summarize_cell_type_composition(profiles.summaries, profiles.schema, comparison=profiles.comparison), frame,
    )
    with pytest.raises(ValueError, match="schema"):
        summarize_cell_type_composition(profiles.summaries)


def test_embedding_of_assigned_cells_matches_explicit_features(analysis):
    states, _, _ = analysis
    actual = compute_cell_state_embedding(states, cap=3, seed=15)
    obs = pd.concat(states.cell_obs)
    features = states.normalized_molecular_features()
    expected = compute_cell_state_embedding(obs, features, comparison=states.prepared.comparison, cap=3, seed=15)
    pd.testing.assert_frame_equal(actual, expected)
    assert set(PLOTS["cell-state-embedding"].columns) <= set(actual)
    assert np.isfinite(actual[["x", "y"]]).all().all()
    assert actual.groupby(["species", "condition", "donor", "cell_type", "state"]).size().max() == 3
    all_cells = compute_cell_state_embedding(obs, features, cap=None).sort_index()
    assert all_cells.index.name == "retained_cell_row"
    assert all_cells.index.tolist() == list(range(len(obs)))
    assert all_cells.state.tolist() == obs.state.tolist()
    with pytest.raises(ValueError, match="align"):
        compute_cell_state_embedding(obs, pd.DataFrame(features))
    with pytest.raises(ValueError, match="positive integer"):
        compute_cell_state_embedding(states, cap=0)


def test_embedding_fits_axes_on_discovery_controls_and_shows_estimation_cells(analysis):
    states, _, _ = analysis
    units = {(sp, next(iter(block.loc[block.condition == 0].donor_id)))
             for sp, block in zip(states.prepared.species, states.cell_obs)}
    split = split_discovery_and_estimation_donors(states.prepared, units)
    assigned = use_annotated_cell_states(split)
    coords = compute_cell_state_embedding(assigned, seed=81, cap=2)
    obs = pd.concat(assigned.cell_obs)
    masks = np.concatenate(split.discovery_masks)
    expected = compute_cell_state_embedding(obs, assigned.normalized_molecular_features(),
                                            seed=81, cap=2, discovery=masks, comparison=split.comparison)
    pd.testing.assert_frame_equal(coords, expected)
    assert not masks[coords.index].any()
    with pytest.raises(ValueError, match="already"):
        compute_cell_state_embedding(assigned, discovery=masks)


def test_attribution_recovers_signed_gene_and_structural_energy(analysis):
    _, _, comparison = analysis
    point = comparison.decomposition
    genes = point.metric.schema.genes
    result = attribute_discordance_to_genes(comparison, panel_genes=[genes[0]])
    expected = direct_attribution(point)
    assert result.gene_energy == {genes[i]: value for i, value in expected.gene_energy.items()}
    for name in SOURCES:
        assert result.gene_source_energy[name] == {genes[i]: value for i, value in expected.gene_source_energy[name].items()}
    total_gene_energy = sum(result.gene_energy.values())
    occupancy = sum(row["estimate"] for row in result.plot_tables["gene_free"]
                    if row["cell_type"] == row["state"] == "overall")
    assert total_gene_energy + occupancy == pytest.approx(point.energy)
    assert all(row["panel"] == (row["gene"] == genes[0]) for row in result.plot_tables["attribution"])
    assert set(row["comparison"] for row in result.plot_tables["network"]) == {comparison.comparison}


def test_coverage_selection_frontier_and_stability_use_named_genes(analysis):
    _, _, comparison = analysis
    point = comparison.decomposition
    names = point.metric.schema.genes
    coverage = evaluate_gene_panel_coverage(comparison, [names[1], 0, 0])
    assert coverage.genes == names[:2]
    assert coverage.targets == evaluate_panel(point, (0, 1)).targets
    targets = {"overall": .4}
    selected = select_minimum_gene_panel(comparison, targets)
    raw = solve_panel(point, targets)
    assert selected.genes == tuple(names[i] for i in raw.genes)
    assert selected.coverage.overall.molecular_fraction >= targets["overall"]
    frontier = compute_gene_panel_frontier(point, [1, 3], candidate_genes=names[:4])
    baseline = panel_frontier(point, [1, 3], candidate_genes=range(4))
    for size, candidate in frontier.items():
        assert candidate.genes == tuple(names[i] for i in baseline[size].genes)
        assert candidate.objective == pytest.approx(baseline[size].objective)
    resamples = (item for item in [comparison, point])
    stability = assess_gene_panel_stability(resamples, targets)
    assert stability.attempted == stability.feasible == stability.certified == 2
    assert stability.mean_jaccard == 1
    assert stability.selection_frequency == {gene: float(gene in selected.genes) for gene in names}
    assert stability.coverage_fractions["overall"] == pytest.approx([selected.coverage.overall.molecular_fraction] * 2)


def test_panel_failures_and_registry_validation(analysis):
    _, _, comparison = analysis
    point = comparison.decomposition
    wrong_schema = replace(point.metric.schema, genes=tuple(reversed(point.metric.schema.genes)))
    other = replace(point, metric=replace(point.metric, schema=wrong_schema))
    with pytest.raises(ValueError, match="ordered"):
        assess_gene_panel_stability([point, other], {"overall": .8})
    with pytest.raises(ValueError, match="at least one"):
        assess_gene_panel_stability([], {"overall": .8})
    for invalid_gene in ["MISSING", False, -1, len(point.metric.schema.genes)]:
        with pytest.raises(ValueError, match="Unknown molecular gene"):
            evaluate_gene_panel_coverage(point, [invalid_gene])
    impossible = select_minimum_gene_panel(point, {"overall": 1}, candidate_genes=[])
    assert impossible.genes is None and impossible.status == "infeasible"
    empty = select_minimum_gene_panel(point, {"overall": 0}, candidate_genes=[])
    assert empty.genes == ()


@pytest.fixture(scope="module")
def reporter_splits():
    schema = Schema(("type",), (("state",),), ("driver", "proxy", "reporter1", "reporter2"),
                    ((0, 1), (2, 3)), (True,))
    train = split_aliquots(*_panel_cells(27, 8, "train", 0), schema)
    heldout = split_aliquots(*_panel_cells(42, 8, "test", .8), schema)
    discovery = fit(train[0], schema, references=(.5,))
    point = fit(heldout[0], schema, references=(.5,), metric=discovery.metric,
                fixed_controls=discovery.controls).primary
    return train, heldout, schema, point


def test_reporter_validation_composes_coordinate_and_pareto_tables(reporter_splits):
    train, heldout, schema, point = reporter_splits
    panels = {"driver": ["driver"], "proxy": ["proxy"], "both": ["driver", "proxy"]}
    coverages = {name: evaluate_gene_panel_coverage(point, genes) for name, genes in panels.items()}
    result = evaluate_heldout_reporter_reconstruction(train, heldout, schema, panels,
                                                      [["reporter1", "reporter2"]], direct_coverage=coverages)
    assert set(result.evaluations) == set(panels)
    coordinates = result.plot_tables["reconstruction"]
    assert all(row["independent"] and row["gene"] in schema.genes[2:] for row in coordinates)
    assert all(set(PLOTS["observed-reconstructed"].columns) <= set(row) for row in coordinates)
    pareto = result.plot_tables["panel_pareto"]
    assert {row["panel"] for row in pareto} == set(panels)
    for row in pareto:
        score = result.evaluations[row["panel"]].scores["overall"]
        assert row["improvement"] == score["relative_improvement"]
        assert row["coverage"] == coverages[row["panel"]].overall.molecular_fraction
        def costs(x):
            return x["size"], -x["coverage"], -x["improvement"]

        dominated = any(costs(other) != costs(row) and all(a <= b for a, b in zip(costs(other), costs(row)))
                        for other in pareto)
        assert row["pareto"] == (not dominated)
    for draw in (pl.plot_panel_coverage_reconstruction_tradeoff, pl.plot_observed_vs_reconstructed_reporters):
        figure = draw(result, dpi=72)
        assert figure.axes
        plt.close(figure)
    only_reconstruction = evaluate_heldout_reporter_reconstruction(train, heldout, schema, ["proxy"], [[2, 3]])
    assert set(only_reconstruction.plot_tables) == {"reconstruction"}


def test_reporter_validation_requires_matching_panels_and_disjoint_units(reporter_splits):
    train, heldout, schema, point = reporter_splits
    coverage = evaluate_gene_panel_coverage(point, ["driver"])
    with pytest.raises(ValueError, match="same selected genes"):
        evaluate_heldout_reporter_reconstruction(train, heldout, schema, ["proxy"], [[2, 3]], direct_coverage=coverage)
    with pytest.raises(ValueError, match="matching labels"):
        evaluate_heldout_reporter_reconstruction(train, heldout, schema, {"a": ["driver"], "b": ["proxy"]},
                                                 [[2, 3]], direct_coverage={"a": coverage})
    with pytest.raises(ValueError, match="disjoint biological"):
        evaluate_heldout_reporter_reconstruction(train, train, schema, ["proxy"], [[2, 3]])
    with pytest.raises(ValueError, match="independent aliquots"):
        evaluate_heldout_reporter_reconstruction(train, (heldout[0], heldout[0]), schema, ["proxy"], [[2, 3]])
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_heldout_reporter_reconstruction(train, heldout, schema, ["proxy", "reporter1"], [[2, 3]])
