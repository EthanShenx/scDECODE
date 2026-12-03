import json
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

import pytest

from scdecode import cli, estimate, viz


def _save_bundle(path):
    return viz.write_plot_bundle(
        path,
        {
            "sources": [
                {"comparison": "Psoriasis", "cell_type": "Keratinocyte", "state": "Basal",
                 "source": "mean", "estimate": .5, "lower": .2, "upper": .8, "status": "supported"},
                {"comparison": "Psoriasis", "cell_type": "Stromal", "state": "Resting",
                 "source": "state", "estimate": -.2, "lower": None, "upper": None, "status": "descriptive"},
                {"comparison": "Second study", "cell_type": "Keratinocyte", "state": "Basal",
                 "source": "mean", "estimate": .1, "status": "descriptive"},
            ],
        },
        metadata={"comparisons": {"Psoriasis": {"limitations": ["A pilot comparison."]}}},
    )


def _fake_worker(monkeypatch):
    requests = []

    def run(command, **kwargs):
        request = json.loads(Path(command[-2]).read_text(encoding="utf-8"))
        requests.append(request)
        for job in request["jobs"]:
            for dest in job["outputs"].values():
                path = Path(dest)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"renderer fixture")
        Path(command[-1]).write_text(json.dumps({
            "failed": {}, "warnings": {}, "palettes": {"source": {"mean": "#7570B3"}},
            "palette_names": {"categorical_palette": "Dark2", "diverging_palette": "RdBu",
                              "sequential_palette": "Blues"},
            "python": {"version": "test renderer", "packages": {}},
        }), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(viz, "find_rscript", lambda _: pytest.fail("default renderer queried R"))
    monkeypatch.setattr(viz.subprocess, "run", run)
    return requests


def test_cli_lists_retained_plots_without_r(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["scdecode", "plot", "--list"])
    monkeypatch.setattr(viz, "find_rscript", lambda _: pytest.fail("listing queried R"))
    cli.main()
    rows = [line.split() for line in capsys.readouterr().out.strip().splitlines()]
    assert {name for _, name in rows} == {
        "disease-response-concordance", "baseline-calibration", "source-waterfall", "source-forest",
        "cell-type-source-heatmap", "source-interaction-heatmap", "source-higher-order-interactions",
        "cell-state-embedding",
        "cell-composition", "source-gene-heatmap", "top-discordance-genes", "dependency-network",
        "correlation-response-heatmap", "attribution-reconstruction-pareto", "observed-reconstructed",
    }
    assert {category for category, _ in rows} == set(viz.CATEGORIES)


def test_cli_propagates_palette_overrides(tmp_path, monkeypatch):
    source = _save_bundle(tmp_path / "plot-data.json")
    requests = _fake_worker(monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "scdecode", "plot", "--results", str(source), "--type", "source-waterfall",
        "--palette", "Set2", "--categorical-palette", "Blues", "--diverging-palette", "Pastel1",
        "--sequential-palette", "PiYG", "--output", str(tmp_path / "plots"),
    ])
    cli.main()
    options = requests[0]["jobs"][0]["opts"]
    assert options["palette"] == "Set2"
    assert options["categorical_palette"] == "Blues"
    assert options["diverging_palette"] == "Pastel1"
    assert options["sequential_palette"] == "PiYG"


def test_interaction_plots_use_separate_orders(tmp_path, monkeypatch):
    pair = {"order": 2, "source_a": "composition", "source_b": "state"}
    triple = {"order": 3, "terms": "composition × state × mean"}
    shared = {"comparison": "Pilot", "statistic": "Factorial projection on total", "estimate": 0.25}
    rows = [{**shared, **pair}, {**shared, **triple}]
    bundle = viz.write_plot_bundle(tmp_path / "plot-data.json", {"interactions": rows})
    requests = _fake_worker(monkeypatch)
    report = viz.plot(bundle, category="decomposition", output=tmp_path / "figures")
    jobs = requests[0]["jobs"]
    assert set(report.rendered) == {"source-interaction-heatmap", "source-higher-order-interactions"}
    assert {job["name"]: job["data"]["interactions"] for job in jobs} == {
        "source-interaction-heatmap": rows[:1],
        "source-higher-order-interactions": rows[1:],
    }
    viz.write_plot_bundle(bundle, {"interactions": rows[:1]})
    second = viz.plot(bundle, category="decomposition", output=tmp_path / "pair-only")
    assert "source-higher-order-interactions" in second.skipped


def test_missing_rscript_identifies_optional_runtime(tmp_path):
    bundle = _save_bundle(tmp_path / "plot-data.json")
    absent = tmp_path / "missing" / "Rscript"
    with pytest.raises(viz.VisualizationError, match="Rscript unavailable.*--rscript"):
        viz.plot(bundle, plot_type="source-forest", output=tmp_path / "plots", rscript=absent)


def test_bad_bundle_version_is_rejected_without_r(tmp_path):
    bundle = tmp_path / "plot-data.json"
    bundle.write_text(json.dumps({"schema_version": "99.0", "tables": {}}), encoding="utf-8")
    with pytest.raises(viz.VisualizationError, match="unsupported plotting schema"):
        viz.load_plot_data(bundle)
    with pytest.raises(viz.VisualizationError, match="non-scalar"):
        viz.write_plot_bundle(bundle, {"scores": [{"comparison": "A", "estimate": [1, 2]}]})


def test_plot_filters_keep_frozen_palette_and_serializes_exact_rows(tmp_path, monkeypatch):
    source = _save_bundle(tmp_path / "plot-data.json")
    saved = source.read_bytes()
    requests = _fake_worker(monkeypatch)
    result = viz.plot(
        source, plot_type="source-forest", output=tmp_path / "plots", formats=("png", "pdf"),
        cell_type="keratinocyte", state="BASAL", source="MEAN", comparison="psoriasis",
        title="Main effects", width=6, height=4, dpi=600, base_size=12,
    )
    assert not result.skipped
    figure_paths = result.rendered["source-forest"]
    assert {path.suffix for path in figure_paths} == {".png", ".pdf"}
    assert all(path.is_file() for path in figure_paths)
    assert requests[0]["levels"]["source"] == ["mean", "state"]
    assert source.read_bytes() == saved
    plot_dir = figure_paths[0].parent
    sidecar = json.loads((plot_dir / "source-forest.data.json").read_text(encoding="utf-8"))
    assert sidecar["tables"]["sources"] == [
        {"comparison": "Psoriasis", "cell_type": "Keratinocyte", "state": "Basal",
         "source": "mean", "estimate": .5, "lower": .2, "upper": .8, "status": "supported"},
    ]
    settings = json.loads((plot_dir / "source-forest.plot.json").read_text(encoding="utf-8"))
    assert settings["plot_type"] == "source-forest"
    assert settings["settings"]["title"] == "Main effects"
    assert settings["settings"]["dpi"] == 600
    assert settings["settings"]["base_size"] == 12
    assert settings["filters"]["state"] == ["BASAL"]
    assert settings["plot_data"] == "source-forest.data.json"
    manifest = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert manifest["rendered"]["source-forest"] == [str(path) for path in figure_paths]


def test_saved_fit_compatibility_never_refits_and_lists_missing_plots(tmp_path, monkeypatch):
    record = tmp_path / "fit.json"
    record.write_text(json.dumps({
        "species_order": ["human", "mouse"],
        "schema": {"types": ["epithelium"], "states": [["basal"]], "genes": [], "supported": [False]},
        "references": {"0.5": {"energy": 0.375, "signed_source_energy": {"composition": 0.375}}},
        "inference": {"status": "insufficient_donors"},
    }), encoding="utf-8")
    requests = _fake_worker(monkeypatch)

    def never_called(*args, **kwargs):
        pytest.fail("rendering saved analysis invoked an estimator")

    monkeypatch.setattr(estimate, "fit", never_called)
    monkeypatch.setattr(estimate, "bootstrap", never_called)
    monkeypatch.setattr(cli, "fit", never_called)
    result = viz.plot(record, category="decomposition", output=tmp_path / "plots")
    assert set(result.rendered) == {"source-waterfall", "source-forest"}
    assert set(result.skipped) == {"cell-type-source-heatmap", "source-interaction-heatmap", "source-higher-order-interactions"}
    for job in requests[0]["jobs"]:
        row, = job["data"]["sources"]
        assert row["source"] == "composition"
        assert row["estimate"] == 0.375
        assert row["status"] == "insufficient_donors"


def test_cell_composition_uses_type_rows_from_legacy_bundle(tmp_path, monkeypatch):
    common = {"comparison": "A vs B", "species": "A", "condition": "Control",
              "cell_type": "epithelial", "view": "donor", "donor": "D01"}
    type_row = {**common, "level": "type", "state": "overall", "fraction": 0.4}
    state_row = {**common, "level": "state", "state": "basal", "fraction": 0.8}
    bundle = viz.write_plot_bundle(tmp_path / "plot-data.json", {"composition": [type_row, state_row]})
    requests = _fake_worker(monkeypatch)

    with pytest.raises(ValueError, match="view"):
        viz.plot(bundle, plot_type="cell-composition", view="state", output=tmp_path / "invalid")
    viz.plot(bundle, plot_type="cell-composition", view="donor", output=tmp_path / "plots")
    assert requests[0]["jobs"][0]["data"]["composition"] == [type_row]

    viz.write_plot_bundle(bundle, {"composition": [state_row]})
    result = viz.plot(bundle, category="landscape", output=tmp_path / "state-only")
    assert "cell-composition" in result.skipped
    assert not result.rendered


def test_reconstruction_excludes_training_rows(tmp_path, monkeypatch):
    base = {"comparison": "Simulation", "source": "mean", "observed": 1,
            "reconstructed": 1.1, "baseline": 0.6, "panel": "P"}
    bundle = viz.write_plot_bundle(tmp_path / "plot-data.json", {
        "reconstruction": [
            {**base, "coordinate": "held-out", "independent": True},
            {**base, "coordinate": "training", "independent": False},
        ],
    })
    requests = _fake_worker(monkeypatch)
    viz.plot(bundle, plot_type="observed-reconstructed", output=tmp_path / "plots")
    assert [row["coordinate"] for row in requests[0]["jobs"][0]["data"]["reconstruction"]] == ["held-out"]


def test_optional_system_r_exports_a_saved_plot(tmp_path):
    rscript = viz.find_rscript()
    if rscript is None:
        pytest.skip("system Rscript is unavailable")
    packages = subprocess.run(
        [str(rscript), "--vanilla", "-e", 'quit(status=as.integer(!all(vapply(c("ggplot2","jsonlite","RColorBrewer","svglite"), requireNamespace, logical(1), quietly=TRUE))))'],
        capture_output=True, timeout=15, check=False,
    )
    if packages.returncode:
        pytest.skip("optional R plotting packages are unavailable")
    result = viz.plot(
        _save_bundle(tmp_path / "plot-data.json"), plot_type="source-forest",
        output=tmp_path / "plots", formats=("pdf", "svg", "png"), dpi=100,
        backend="r", rscript=rscript, palette="set2", categorical_palette="Accent",
    )
    pdf, svg, png = result.rendered["source-forest"]
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert b"<svg" in svg.read_bytes()[:1000]
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    config = json.loads(svg.with_suffix(".plot.json").read_text())
    assert config["settings"]["palette"] == "set2"
    assert config["settings"]["diverging_palette"] is None
    assert config["palette_names"] == {"categorical_palette": "Accent", "diverging_palette": "Set2",
                                       "sequential_palette": "Set2"}
    assert config["palettes"]["source"] == {"mean": "#FDC086", "state": "#BEAED4"}
    for color in config["palettes"]["source"].values():
        assert color.upper() in svg.read_text().upper()
    labels = ElementTree.parse(svg).findall(".//{*}text")
    assert labels
    for label in labels:
        style = dict(item.strip().split(":", 1) for item in label.get("style").split(";") if item.strip())
        assert float(style["font-size"].removesuffix("px")) == pytest.approx(11, abs=0.01)
        assert style.get("fill", "black").strip().lower() in {"black", "#000000"}
        assert style.get("font-weight", "normal").strip() in {"normal", "400"}
    with pytest.raises(viz.VisualizationError, match="(?i)RColorBrewer.*unknownpalette|unknownpalette.*RColorBrewer"):
        viz.plot(tmp_path / "plot-data.json", all_plots=True, palette="UnknownPalette",
                 output=tmp_path / "invalid", rscript=rscript)


def test_brewer_scales_and_separator_in_system_r():
    rscript = viz.find_rscript()
    if rscript is None:
        pytest.skip("system Rscript is unavailable")
    theme = Path(viz.__file__).with_name("visualization") / "theme.R"
    command = """
        if (!requireNamespace("RColorBrewer", quietly=TRUE)) quit(status=77)
        source(commandArgs(trailingOnly=TRUE)[1])
        stopifnot(identical(sc_clean_text(paste("A", intToUtf8(183), "B")), "A, B"))
        stopifnot(identical(sc_diverging(), rev(RColorBrewer::brewer.pal(11, "RdBu"))))
        stopifnot(identical(sc_sequential(), RColorBrewer::brewer.pal(9, "Blues")))
        opts <- list(categorical_palette="Blues")
        group_order <- list(group=c("Ant", "Bear", "Cat", "Dog"))
        meta <- sc_palette_meta(list(), group_order, opts)
        all_groups <- sc_colors(meta, "group", group_order$group, opts)
        stopifnot(identical(sc_colors(meta, "group", c("Dog", "Ant"), opts),
                            all_groups[c("Dog", "Ant")]))
        info <- RColorBrewer::brewer.pal.info
        for (name in rownames(info)) {
          opts <- list(palette=tolower(name))
          stopifnot(all(unlist(sc_palette_names(opts)) == name))
          stopifnot(length(sc_diverging(opts)) == info[name, "maxcolors"],
                    length(sc_sequential(opts)) == info[name, "maxcolors"])
          for (n in c(1, 2, 5, 20)) {
            groups <- c(as.character(seq_len(n)), "unresolved")
            colors <- sc_palette(groups, "group", opts)
            stopifnot(identical(names(colors), groups), length(unique(colors[seq_len(n)])) == n,
                      colors[["unresolved"]] == SC_NEUTRAL, !anyNA(colors))
          }
        }
    """
    run = subprocess.run([str(rscript), "--vanilla", "-e", command, str(theme)],
                         capture_output=True, text=True, timeout=20)
    if run.returncode == 77:
        pytest.skip("RColorBrewer is unavailable")
    assert run.returncode == 0, run.stderr


def test_default_python_exports_without_r(tmp_path, monkeypatch):
    monkeypatch.setattr(viz, "find_rscript", lambda _: pytest.fail("Python rendering queried R"))
    monkeypatch.setenv("SCDECODE_RSCRIPT", "/missing/Rscript")
    bundle = _save_bundle(tmp_path / "plot-data.json")
    result = viz.plot(bundle, plot_type="source-waterfall", formats=("svg", "png", "pdf"),
                      palette="Accent", title="Python waterfall", caption="Saved estimates",
                      width=5, height=4, dpi=100)
    svg, png, pdf = result.rendered["source-waterfall"]
    assert svg.parent.parent.name == "figures-python"
    assert png.read_bytes()[16:24] == (500).to_bytes(4, "big") + (400).to_bytes(4, "big")
    assert pdf.read_bytes().startswith(b"%PDF-")
    text = "".join(ElementTree.parse(svg).getroot().itertext())
    assert "Python waterfall" in text and "Saved estimates" in text
    config = json.loads(svg.with_suffix(".plot.json").read_text())
    assert config["backend"] == "python" and "plotnine" in config["python"]["packages"]
    assert config["palettes"]["source"]["mean"] == "#FDC086"
    assert "source-waterfall.svg" in result.gallery.read_text()
    with pytest.raises(viz.VisualizationError, match="Unknown RColorBrewer palette"):
        viz.plot(bundle, plot_type="source-waterfall", palette="InvalidPalette")


def test_python_source_axes_spell_out_the_same_names(tmp_path):
    names = {
        "composition": "Cell-type composition",
        "state": "State occupancy",
        "mean": "Mean expression",
        "variability": "Marginal variability",
        "dependence": "Within-state dependence",
    }
    rows = [{"comparison": "Example", "source": source, "estimate": i, "status": "point_estimate"}
            for i, source in enumerate(names, start=1)]
    sources = list(names)
    pairs = [{"comparison": "Example", "source_a": first, "source_b": second,
              "order": 2, "estimate": .1, "statistic": "Factorial projection on total"}
             for first, second in zip(sources, sources[1:] + sources[:1])]
    bundle = viz.write_plot_bundle(tmp_path / "plot-data.json", {
        "sources": rows,
        "contextual_sources": [{**row, "cell_type": "T cell", "state": "overall"} for row in rows],
        "interactions": pairs,
        "attribution": [{**row, "gene": "G1"} for row in rows],
    })
    result = viz.plot(bundle, all_plots=True, formats=("svg",), dpi=100)
    for name in ("source-waterfall", "cell-type-source-heatmap", "source-interaction-heatmap", "source-gene-heatmap"):
        plot, = result.rendered[name]
        text = " ".join(" ".join(ElementTree.parse(plot).getroot().itertext()).split())
        assert all(label in text for label in names.values()), name
