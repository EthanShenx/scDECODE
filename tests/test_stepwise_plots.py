from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
import numpy as np
import pandas as pd
import pytest

from scdecode import pl, viz
from scdecode.analysis import (
    ConditionProfiles, StepwiseDecomposition, build_shared_control_reference,
    compute_species_disease_responses, transport_disease_responses,
)
from scdecode.estimate import Uncertainty, fit
from scdecode.pipeline import AnnDataResult, DonorStateProfiles
from scdecode.simulate import simulate_cells
from scdecode.summaries import summarize


@pytest.fixture(scope="module")
def fitted_units():
    sim = simulate_cells("mixed", donors=5, cells=150, seed=41)
    donors = summarize(sim.matrix, sim.obs, sim.schema)
    model = fit(donors, sim.schema, species=("B", "A"), references=(0.5, 1.0))
    return model, donors


def test_named_plot_draws_without_files_and_saves_without_gallery(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [{"comparison": "Test", "source": "mean", "estimate": 1.0, "status": "descriptive"}]
    bundle = {"schema_version": "1.0", "tables": {"sources": rows},
              "metadata": {"label_orders": {"source": ["composition"]}}}
    original = deepcopy(bundle)
    native = pl.plot_source_contribution_forest(bundle, dpi=72)
    assert isinstance(native, Figure)
    assert not list(tmp_path.iterdir())
    plt.close(native)
    assert bundle == original
    figure = pl.plot_source_contribution_forest({"sources": pd.DataFrame(rows)}, output="source.svg", dpi=72)
    assert Path("source.svg").read_text().count("<text") > 0
    assert [p.name for p in tmp_path.iterdir()] == ["source.svg"]
    plt.close(figure)


def test_molecular_plots_identify_species_direction_and_single_subtype():
    common = {"comparison": "Trial", "cell_type": "immune", "state": "immune", "gene": "G1",
              "component": "variability", "scale": "Log standard deviation"}
    responses = pd.DataFrame([{**common, "species_a": "human", "species_b": "mouse",
                               "response_a": -1.5, "response_b": 2.0}])
    profiles = pd.DataFrame([{**common, "species": species, "condition": condition, "profile": "original",
                              "estimate": estimate}
                             for species, disease in [("human", .5), ("mouse", 4.)]
                             for condition, estimate in [("Control", 2.), ("Disease", disease)]])
    concordance = pl.plot_disease_response_concordance({"responses": responses}, source="variability")
    calibration = pl.plot_baseline_calibration({"profiles": profiles}, source="variability")
    try:
        for figure, expected in [(concordance, ("human down, mouse up", "Both up")),
                                 (calibration, ("human -1.5", "mouse +2"))]:
            figure.canvas.draw()
            labels = " ".join(text.get_text() for text in figure.findobj(Text))
            assert all(s in labels for s in (*expected, "Cell type = immune", "Subtype = immune"))
    finally:
        plt.close(concordance)
        plt.close(calibration)


def test_legacy_correlation_difference_uses_saved_species_order():
    row = {"comparison": "Trial", "cell_type": "T cell", "state": "T cell", "module": "M",
           "gene": "A", "gene_b": "B", "order_a": 0, "order_b": 1, "status": "supported"}
    tables = {"correlations": [{**row, "estimate": value, "panel": panel}
                               for panel, value in [("mouse", .1), ("human", .3), ("Difference", .2)]],
              "responses": [{**row, "species_a": "human", "species_b": "mouse"}]}
    filters = viz._plot_filters((), (), (), (), (), ())
    name = "correlation-response-heatmap"
    rows = viz._selected_tables(tables, name, viz.PLOTS[name], filters)["correlations"]
    assert {(r["species_a"], r["species_b"]) for r in rows} == {("human", "mouse")}
    assert all("species_a" not in r for r in tables["correlations"])
    tables["responses"] = []
    assert viz._selected_tables(tables, name, viz.PLOTS[name], filters)["correlations"] == tables["correlations"]


def test_reference_selection_and_balanced_intervals(fitted_units):
    model, _ = fitted_units
    forest = viz.PLOTS["source-forest"]
    uncertainty = Uncertainty("interior", 25, 25, .03,
                              {"signed_contributions": {"mean": (.1, .5)}}, {}, ())
    rows = pl._bundle(model, forest, uncertainty)["tables"]["sources"]
    mean, = (row for row in rows if row["source"] == "mean")
    assert (mean["lower"], mean["upper"]) == (.1, .5)
    discordance = StepwiseDecomposition(model, 1., comparison="Trial")
    alternate = pl._bundle(discordance, forest, None)["tables"]["sources"]
    assert {row["source"]: row["estimate"] for row in alternate} == model.reference_results[1.].signed_contributions
    assert all(row["lower"] is None and "weight 1" in row["comparison"] for row in alternate)
    with pytest.raises(ValueError, match="balanced reference"):
        pl.plot_source_contribution_forest(discordance, uncertainty=uncertainty)


def test_early_profiles_and_saved_baselines(fitted_units):
    model, donors = fitted_units
    profiles = ConditionProfiles(model.schema, model.species, model.controls, model.cases, model.support,
                                 model.covariates, model.study, model.min_donors, comparison="Trial")
    responses = compute_species_disease_responses(profiles)
    transported = transport_disease_responses(responses, build_shared_control_reference(profiles))
    spec = viz.PLOTS["baseline-calibration"]
    original = pl._bundle(profiles, spec, None)
    assert original["metadata"]["label_orders"]["species"] == ["B", "A"]
    assert {row["profile"] for row in original["tables"]["profiles"]} == {"original"}
    calibrated = pl._bundle(transported, spec, None)
    completed = pl._bundle(model, spec, None)
    rows = calibrated["tables"]["profiles"]
    assert {row["profile"] for row in rows} == {"original", "transported"}
    assert all(row["donor"] is None and row["comparison"] == "Trial" for row in rows)
    np.testing.assert_allclose([row["estimate"] for row in rows],
                               [row["estimate"] for row in completed["tables"]["profiles"]])
    run = AnnDataResult(model, donors, None, None, pd.DataFrame(), ())
    observations = pl._bundle(run, spec, None)["tables"]["profiles"]
    assert any(row["donor"] and row["value"] is not None for row in observations)
    assert pl._bundle(run, viz.PLOTS["cell-composition"], None)["tables"]["composition"]
    with pytest.raises(viz.VisualizationError, match="compute_cell_state_embedding"):
        pl.plot_cell_state_embedding(model)
    with pytest.raises(viz.VisualizationError, match="independent reporter"):
        pl.plot_observed_vs_reconstructed_reporters(model)



def test_stepwise_baseline_donor_overlay_matches_saved_fit(fitted_units, tmp_path):
    from scdecode.cli import fit_record, json_compatible
    from scdecode.viz_data import fitted_plot_tables

    model, summaries = fitted_units
    donors = DonorStateProfiles(summaries, None, model.schema, model.species, model.study, model.covariates,
                                model.min_donors, {}, "Trial", 25, 43)
    profiles = ConditionProfiles(model.schema, model.species, model.controls, model.cases, model.support,
                                 model.covariates, model.study, model.min_donors, comparison="Trial")
    transported = transport_disease_responses(compute_species_disease_responses(profiles),
                                              build_shared_control_reference(profiles))
    comparison = StepwiseDecomposition(model, 0.5, comparison="Trial")
    spec = viz.PLOTS["baseline-calibration"]
    tables = fitted_plot_tables(model, summaries, json_compatible(fit_record(model)), "Trial")
    metadata = {"label_orders": {"species": list(model.species), "condition": ["Control", "Disease"],
                                 "cell_type": list(model.schema.types)}}
    path = viz.write_plot_bundle(tmp_path / "plot-data.json", tables, metadata=metadata)
    for result in (transported, comparison):
        assert pl._bundle(result, spec, None, donors)["tables"]["profiles"] == tables["profiles"]
    plt.close(pl.plot_baseline_calibration(path, output=tmp_path / "saved.png", dpi=72))
    plt.close(pl.plot_baseline_calibration(transported, donors=donors, output=tmp_path / "stepwise.png", dpi=72))
    np.testing.assert_array_equal(plt.imread(tmp_path / "saved.png"), plt.imread(tmp_path / "stepwise.png"))
    with pytest.raises(ValueError, match="ordered species"):
        pl.plot_baseline_calibration(transported, donors=replace(donors, species=donors.species[::-1]))


def test_every_registered_figure_has_a_named_function(monkeypatch):
    catalog = {
        "population-decomposition": pl.plot_population_decomposition,
        "disease-response-concordance": pl.plot_disease_response_concordance,
        "baseline-calibration": pl.plot_baseline_calibration,
        "source-waterfall": pl.plot_source_contribution_waterfall,
        "source-forest": pl.plot_source_contribution_forest,
        "cell-type-source-heatmap": pl.plot_cell_type_source_heatmap,
        "source-interaction-heatmap": pl.plot_pairwise_source_interaction_heatmap,
        "source-higher-order-interactions": pl.plot_higher_order_source_interactions,
        "cell-state-embedding": pl.plot_cell_state_embedding,
        "cell-composition": pl.plot_cell_type_composition,
        "source-gene-heatmap": pl.plot_source_gene_heatmap,
        "top-discordance-genes": pl.plot_top_discordance_genes,
        "dependency-network": pl.plot_gene_dependence_network,
        "correlation-response-heatmap": pl.plot_correlation_response_heatmap,
        "attribution-reconstruction-pareto": pl.plot_panel_coverage_reconstruction_tradeoff,
        "observed-reconstructed": pl.plot_observed_vs_reconstructed_reporters,
    }
    assert set(catalog) == set(viz.PLOTS)
    monkeypatch.setattr(pl, "_figure", lambda data, name, **kwargs: name)
    assert all(fn(None) == name for name, fn in catalog.items())
    assert pl.plot_null_calibration(None) == "null-calibration"
