import json

import matplotlib.pyplot as plt
import numpy as np

from scdecode import cli, pl, viz
from scdecode.population_decomposition import build_population_decomposition


def _report(with_donors=True):
    bounds = {"type": [0.10, 0.10], "within_type": [0, .1], "occupancy": [.1, .2],
              "molecular": [.2, .3], "total": [.3, .5]}
    result = {"method": "labelled_population_hellinger", "comparison": "Synthetic response",
              "mapping_bounds": bounds, "mappings": {"identity": {"bounds": bounds}}}
    if with_donors:
        result["mappings"]["identity"]["inference"] = {
            "confidence": .95, "energy_intervals": {k: [0., 1.] for k in bounds},
        }
    return result


def test_public_plot_displays_ranges_points_and_donor_confidence_without_midpoints(tmp_path):
    report = _report()
    report["decomposition"] = build_population_decomposition(report)
    path = tmp_path / "decomposition.svg"
    figure = pl.plot_population_decomposition(report, output=path)
    ax = figure.axes[0]
    saved = path.read_text()
    assert "95% donor interval" in saved and "Finite-sample" in saved
    assert "0–1" in saved
    assert "0.3–0.5" in saved
    assert "Population response decomposition" in saved
    # Only the identified cell-type contribution gets a dot.
    dots = [line for line in ax.get_lines() if line.get_marker() == "o"]
    assert len(dots) == 1
    np.testing.assert_allclose(dots[0].get_xdata(), [.1])
    fitted_ranges = [line for line in ax.get_lines() if line.get_linewidth() == 4]
    assert any(np.allclose(line.get_xdata(), [.3, .5]) for line in fitted_ranges)
    assert .5 <= ax.get_xlim()[1] < .75  # Donor intervals extend to 1.
    assert not any(line.get_marker() == "|" and line.get_linewidth() != 4 for line in ax.get_lines())
    plt.close(figure)


def test_cli_plots_saved_population_fit_even_with_stale_moment_sidecar(tmp_path):
    report = _report(False)
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps(report))
    fit.with_suffix(".plot-data.json").write_text(json.dumps({"schema_version": "1.0", "tables": {}}))
    dest = tmp_path / "fig"
    cli.main(["plot", "--type", "population-decomposition", "--results", str(fit), "--output", str(dest),
              "--format", "svg", "--dpi", "72"])
    out = dest / "decomposition" / "population-decomposition.svg"
    svg = out.read_text()
    assert "Descriptive fit" in svg and "donor interval" not in svg.lower()
    assert viz.load_plot_data(fit)["tables"]["population_components"][0]["interval_method"] is None
    assert "population_components" in viz.load_plot_data(tmp_path)["tables"]
    assert "population-decomposition" in json.loads((dest / "manifest.json").read_text())["rendered"]


def test_plot_only_shows_transcript_increments_within_measurement_depth(tmp_path):
    report = _report(False)
    report["depth"] = 1
    bounds = report["mappings"]["identity"]["bounds"]
    bounds.update(molecular_mean=bounds["molecular"], molecular_second_order=[0., 0.],
                  molecular_higher_order=[0., 0.])
    path = tmp_path / "shallow.svg"
    fig = pl.plot_population_decomposition(report, output=path)
    saved = path.read_text()
    assert "One transcript" in saved
    assert "Added by a second transcript" not in saved
    assert "Added beyond two transcripts" not in saved
    plt.close(fig)


def test_saved_biological_attribution_uses_distinct_labels_and_shows_unavailable_terms(tmp_path):
    report = _report(False)
    summary = build_population_decomposition(report)
    # These are the saved records, including an unavailable contrast and a measured zero.
    summary["rows"].extend([
        {"key": "molecular_location", "parent": "molecular", "label": "Mean expression",
         "estimate": .1, "fitted_bounds": [.1, .1]},
        {"key": "molecular_variability", "parent": "molecular", "label": "Within-gene variability and shape",
         "estimate": None, "fitted_bounds": None},
        {"key": "molecular_dependence", "parent": "molecular", "label": "Gene–gene dependence",
         "estimate": 0., "fitted_bounds": [0., 0.]},
    ])
    report["decomposition"] = summary
    path = tmp_path / "biological.svg"
    fig = pl.plot_population_decomposition(report, output=path)
    ax = fig.axes[0]
    labels = [item.get_text() for item in ax.texts]
    assert "Within-gene variability and shape" in labels and "—" in labels
    assert "Mean expression" in labels and "Gene–gene dependence" in labels
    assert "One transcript" not in labels
    assert any(line.get_marker() == "o" and line.get_xdata()[0] == 0 for line in ax.get_lines())
    plt.close(fig)


def test_population_mapping_views_and_filtered_source_waterfall():
    report = _report(False)
    summary = build_population_decomposition(report)
    mapped = summary["by_mapping"]["identity"]
    mapped["fine_rows"] = [dict(row, fitted_bounds=[.4, .4], estimate=.4)
                           if row["key"] == "type" else row for row in mapped["rows"]]
    figure = pl.plot_source_contribution_waterfall(summary, mapping="identity", resolution="fine",
                                                   source="composition")
    assert not figure.axes[0].patches
    assert "fine" in figure.axes[0].get_title(loc="left")
    assert list(figure.axes[0].lines[0].get_xdata()) == [.4]
    plt.close(figure)


def test_directory_routes_moment_and_population_forests_to_separate_files(tmp_path):
    report = _report(False)
    (tmp_path / "population.json").write_text(json.dumps(report))
    viz.write_plot_bundle(tmp_path / "moment.plot-data.json", {"sources": [
        {"comparison": "Moment fit", "source": "mean", "estimate": .35, "status": "descriptive",
         "lower": None, "upper": None, "share": None},
    ]})
    output = tmp_path / "plots"
    result = viz.plot(tmp_path, plot_type="source-forest", output=output, formats="svg", dpi=72)
    assert set(result.rendered) == {"source-forest", "population-source-forest"}
    for name, table in [("source-forest", "sources"), ("population-source-forest", "population_components")]:
        metadata = json.loads((output / "decomposition" / f"{name}.plot.json").read_text())
        assert metadata["renderer"] == name
        data = json.loads((output / "decomposition" / f"{name}.data.json").read_text())
        assert set(data["tables"]) == {table}
    figure = pl.plot_source_contribution_forest(tmp_path, comparison="Synthetic response")
    assert figure.axes[0].get_xlabel() == "Fitted contribution (H²)"
    plt.close(figure)
