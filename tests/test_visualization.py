import json
from pathlib import Path
import re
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
        "cell-subtype-embedding", "population-decomposition",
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


def test_subtype_cli_filter_and_embedding_alias_keep_full_registry(tmp_path, monkeypatch):
    base = dict(comparison="Pilot", species="Human", condition="Control", cell_type="Skin",
                x=0.0, y=1.0, status="annotated")
    source = viz.write_plot_bundle(tmp_path / "fit.plot-data.json", {"embedding": [
        {**base, "subtype": "Basal"}, {**base, "subtype": "Other"}]})
    requests = _fake_worker(monkeypatch)
    for name, flag in [("cell-subtype-embedding", "--subtype"), ("cell-state-embedding", "--state")]:
        monkeypatch.setattr(sys, "argv", ["scdecode", "plot", "--results", str(source), "--type", name,
                                         flag, "basal", "--output", str(tmp_path / "plots")])
        cli.main()
        result = requests[-1]
        assert [r["state"] for r in result["jobs"][0]["data"]["embedding"]] == ["Basal"]
        assert result["levels"]["state"] == ["Basal", "Other"]
    saved = json.loads((tmp_path / "plots/landscape/cell-state-embedding.data.json").read_text())
    assert saved["metadata"]["label_orders"]["state"] == ["Basal", "Other"]


def test_subtype_composition_preserves_parent_denominator_and_legacy_rows():
    base = dict(comparison="Pilot", cell_type="Skin", species="Human", condition="Disease",
                donor="Sample", view="donor")
    table = {"composition": [{**base, "state": state, "level": level, "fraction": value} for
                             level, state, value in [("type", "overall", .4), ("state", "Basal", .3),
                                                     ("state", "Differentiated", .7)]]}
    name = "cell-composition"
    def select(subtype=(), view=None):
        filters = viz._plot_filters((), (), (), (), (), (), subtype=subtype)
        return viz._selected_tables(table, name, viz.PLOTS[name], filters, view)["composition"]
    assert [row["fraction"] for row in select()] == [.4]
    assert [row["fraction"] for row in select("overall")] == [.4]
    assert [row["fraction"] for row in select(view="subtype")] == [.3, .7]
    assert [row["fraction"] for row in select("Basal")] == [.3]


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


def test_legacy_panel_selection_is_ignored_without_losing_gene_or_reporter_data(tmp_path):
    row = {"comparison": "Trial", "gene": "A", "estimate": .5}
    tables = {
        "attribution": [{**row, "panel": True}],
        "network": [{**row, "gene_b": "B", "panel": True, "panel_b": False}],
        "panel_membership": [row], "panel_coverage": [row], "stability": [row],
        "correlations": [{**row, "panel": "human"}],
        "reconstruction": [{**row, "panel": "Prespecified markers"}],
    }
    path = tmp_path / "old.plot-data.json"
    path.write_text(json.dumps({"schema_version": "1.0", "tables": tables}))
    clean = viz.load_plot_data(path)["tables"]
    assert set(clean) == {"attribution", "network", "correlations", "reconstruction"}
    assert clean["attribution"] == [row]
    assert clean["network"] == [{**row, "gene_b": "B"}]
    assert clean["correlations"] == tables["correlations"]
    assert clean["reconstruction"] == tables["reconstruction"]
    assert json.loads(path.read_text())["tables"] == tables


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
    assert set(result.rendered) == {"cell-composition"}
    assert requests[-1]["jobs"][0]["data"]["composition"] == [state_row]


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


def _system_r_with_svg():
    rscript = viz.find_rscript()
    if rscript is None:
        pytest.skip("system Rscript is unavailable")
    packages = subprocess.run(
        [str(rscript), "--vanilla", "-e", 'quit(status=as.integer(!all(vapply(c("ggplot2","jsonlite","RColorBrewer","svglite"), requireNamespace, logical(1), quietly=TRUE))))'],
        capture_output=True, timeout=15, check=False,
    )
    if packages.returncode:
        pytest.skip("optional R plotting packages are unavailable")
    return rscript


def test_r_population_figures_distinguish_bounds_from_identified_waterfall(tmp_path):
    rscript = _system_r_with_svg()
    sources = ("type", "within_type", "molecular_location", "molecular_variability", "molecular_dependence")
    values = dict(zip(sources, (.08, .06, .04, .02, .10)))
    values.update(total=.30, occupancy=.14, molecular=.16)
    rows = [dict(comparison="Trial", key=k, label=k, is_leaf=k in sources, leaf_count=len(sources),
                 estimate=x, fitted_low=x, fitted_high=x, share=100 * x / .30,
                 share_low=100 * x / .30, share_high=100 * x / .30, confidence=.95,
                 finite_sample_low=0, finite_sample_high=1, direct_low=x / 2, direct_high=2 * x,
                 finite_sample_share_low=None, finite_sample_share_high=None,
                 direct_share_low=15., direct_share_high=85.,
                 interval_method="Finite-sample", interval_low=0., interval_high=1.)
            for k, x in values.items()]
    bounded = [dict(row, estimate=None, fitted_low=.01, fitted_high=.15)
               if row["key"] == "molecular_location" else row for row in rows]
    locations = [dict(comparison="Trial", mapping=m, level="state", cell_type="T", state="A",
                      state_label="T / A", key="occupancy", estimate=None, fitted_low=.01, fitted_high=.09)
                 for m in ("Anatomy", "Atlas")]
    jobs = [
        ("source-waterfall", "population-source-waterfall", {"population_components": rows}, {}),
        ("partial-waterfall", "population-source-waterfall", {"population_components": bounded}, {}),
        ("source-forest", "population-source-forest", {"population_components": rows},
         {"view": "share", "statistic": "direct"}),
        ("population-decomposition", "population-decomposition", {"population_components": rows}, {"view": "share"}),
        ("cell-type-source-heatmap", "population-source-heatmap", {"population_locations": locations}, {}),
    ]
    request = {"metadata": {}, "levels": {}, "jobs": [
        {"name": name, "renderer": renderer, "category": "decomposition", "data": tables,
         "opts": {"base_size": 10, "dpi": 100, "width": 11, "height": 5, **options},
         "outputs": {"svg": str(tmp_path / f"{name}.svg")}} for name, renderer, tables, options in jobs
    ]}
    report = viz._render_request(request, "r", rscript, 45)
    assert not report["failed"] and not report["warnings"]
    def labels(name):
        return " ".join(ElementTree.parse(tmp_path / f"{name}.svg").getroot().itertext())
    assert "Cumulative squared Hellinger" in labels("source-waterfall")
    assert "0.01–0.15" in labels("partial-waterfall") and "Cumulative squared Hellinger" not in labels("partial-waterfall")
    assert "95% direct donor interval" in labels("source-forest") and "15–85" in labels("source-forest")
    assert "Total discrepancy" not in labels("source-forest")
    assert "95% finite-sample donor interval" in labels("population-decomposition")
    assert "—" in labels("population-decomposition")
    heatmap = labels("cell-type-source-heatmap")
    assert all(s in heatmap for s in ("T / A", "Anatomy", "Atlas", "Fitted lower bound", "Fitted upper bound"))


def test_r_ranking_keeps_duplicate_gene_rows_and_keys_at_the_left(tmp_path):
    rscript = _system_r_with_svg()
    rows = [dict(comparison="Trial", component="mean", species_a="human", species_b="mouse",
                 gene="GENE1", cell_type="Immune", state=subtype, response_a=value, response_b=0)
            for subtype, value in (("Myeloid", 2.0), ("Lymphoid", 1.0))]
    bundle = viz.write_plot_bundle(tmp_path / "input.json", {"responses": rows})
    name = "top-discordance-genes"
    svg, = viz.plot(bundle, plot_type=name, formats=("svg",), rscript=rscript).rendered[name]
    drawing = ElementTree.parse(svg)
    text = drawing.findall(".//{*}text")
    genes = [item for item in text if item.text == "GENE1"]
    assert len(genes) == 2
    for name in ("Immune", "Myeloid", "Lymphoid"):
        assert sum(item.text == name for item in text) == 1
    segments = []
    for line in drawing.findall(".//{*}polyline"):
        points = line.attrib["points"].split()
        if len(points) == 2:
            segments.append([tuple(map(float, point.split(","))) for point in points])
    horizontal_ticks = [(min(x1, x2), y1) for (x1, y1), (x2, y2) in segments
                        if y1 == y2 and 2 <= abs(x2 - x1) <= 10]
    vertical_ticks = sorted((x1, max(y1, y2)) for (x1, y1), (x2, y2) in segments
                            if x1 == x2 and 2 <= abs(y2 - y1) <= 10)
    columns = ("Cell type", "Subtype", "Gene", "human", "mouse", "human − mouse")
    anchors = []
    for column in columns:
        label, = [t for t in text if t.text == column and "rotate" in t.get("transform", "")]
        transform = re.fullmatch(r"translate\(([-.\d]+),([-.\d]+)\) rotate\(-45\)", label.attrib["transform"])
        assert transform and label.get("text-anchor") == "end"
        anchors.append(tuple(map(float, transform.groups())))
    assert [x for x, y in anchors] == sorted(x for x, y in anchors)
    assert all(abs(y - anchors[0][1]) < .2 for x, y in anchors)
    assert len(vertical_ticks) == 3
    assert all(85 < right[0] - left[0] < 105 for left, right in zip(vertical_ticks, vertical_ticks[1:]))
    for (label_x, baseline_y), (tick_x, tip_y) in zip(anchors[3:], vertical_ticks):
        # At 45°, advancing from the top alignment point to the SVG text
        # baseline shifts both coordinates equally. The top has an 8 pt margin.
        shift = baseline_y - (tip_y + 8)
        assert 0 < shift < 9
        assert abs(label_x - shift - tick_x) < .2
    for gene in genes:
        baseline = float(gene.attrib["y"])
        assert any(abs(y - baseline) < 6 and x - float(gene.attrib["x"]) >= 5 for x, y in horizontal_ticks)
        # Match the square and circle on this row, excluding legend keys below the panel.
        squares = [r for r in drawing.findall(".//{*}rect") if "x" in r.attrib
                   and float(r.attrib["width"]) < 12
                   and abs(float(r.attrib["y"]) + float(r.attrib["height"]) / 2 - baseline) < 6]
        circles = [c for c in drawing.findall(".//{*}circle") if abs(float(c.attrib["cy"]) - baseline) < 6]
        square_x, = [float(r.attrib["x"]) + float(r.attrib["width"]) / 2 for r in squares]
        subtype_x, = [float(c.attrib["cx"]) for c in circles]
        gene_left = float(gene.attrib["x"]) - float(gene.attrib["textLength"].removesuffix("px"))
        assert 17 < subtype_x - square_x < 19
        assert 6 < gene_left - subtype_x < 12


def test_optional_system_r_exports_a_saved_plot(tmp_path):
    rscript = _system_r_with_svg()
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
        "composition": "Cell type composition",
        "state": "Subtype occupancy",
        "mean": "Mean expression",
        "variability": "Marginal variability",
        "dependence": "Within-subtype dependence",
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


@pytest.mark.parametrize("backend", ["python", "r"])
def test_context_heatmap_preserves_signed_scale_and_marks_cell_hierarchy(tmp_path, backend):
    rscript = _system_r_with_svg() if backend == "r" else None
    contexts = [("Keratinocyte", "overall"), ("Keratinocyte", "Basal"),
                ("Stromal", "T_resting"), ("Stromal", "T resting")]
    rows = [{"comparison": "Trial", "source": "mean", "estimate": i - 1.0, "status": "supported",
             "cell_type": cell_type, "state": subtype} for i, (cell_type, subtype) in enumerate(contexts)]
    bundle = viz.write_plot_bundle(tmp_path / "input.json", {"contextual_sources": rows})
    name = "cell-type-source-heatmap"
    result = viz.plot(bundle, plot_type=name, subtype=[state for _, state in contexts],
                      formats=("svg",), dpi=72, backend=backend, rscript=rscript)
    svg, = result.rendered[name]
    labels = [t.text for t in ElementTree.parse(svg).findall(".//{*}text") if t.text]
    assert {"Cell type", "Subtype", "Keratinocyte", "Basal", "Stromal", "T_resting", "T resting",
            "Stromal / T_resting", "Stromal / T resting"} <= set(labels)
    assert "Signed" in " ".join(labels) and "-1.00" in labels and "1.00" in labels
    palettes = json.loads(svg.with_suffix(".plot.json").read_text())["palettes"]
    markup = svg.read_text().upper()
    for key, values in [("cell_type", {"Keratinocyte", "Stromal"}), ("state", {"Basal", "T_resting", "T resting"})]:
        assert set(palettes[key]) == values
        for color in palettes[key].values():
            assert markup.count(color.upper()) >= 2


@pytest.mark.parametrize("backend", ["python", "r"])
def test_landscape_legends_preserve_every_subtype_and_filtered_colors(tmp_path, backend):
    from scdecode.plotting.theme import PaletteMeta

    rscript = _system_r_with_svg() if backend == "r" else None
    common = dict(comparison="Study", species="Human", condition="Control", status="annotated")
    cells = [{**common, "x": i, "y": i % 3, "cell_type": "Skin" if i % 2 else "Blood",
              "state": f"Subtype {i:02d}"} for i in range(15)]
    rows = [{**row, "view": "group", "donor": "Group average", "level": "state",
             "fraction": 1 / (7 if row["cell_type"] == "Skin" else 8)} for row in cells]
    bundle = viz.write_plot_bundle(tmp_path / "input.json", {"embedding": cells, "composition": rows})
    colors = PaletteMeta(viz._color_levels(viz.load_plot_data(bundle)), {})
    full_states = colors.colors("subtype", [row["state"] for row in cells])
    full_types = colors.colors("cell_type", [row["cell_type"] for row in cells])
    assert len(set(full_states.values())) == len(cells)

    for name, subtypes in [("cell-subtype-embedding", list(full_states)), ("cell-composition", ["Subtype 14"])]:
        options = {} if name == "cell-subtype-embedding" else {"subtype": subtypes}
        result = viz.plot(bundle, plot_type=name, formats=("svg",), dpi=72, backend=backend,
                          rscript=rscript, width=9, height=6, **options)
        svg, = next(iter(result.rendered.values()))
        text = {node.text for node in ElementTree.parse(svg).findall(".//{*}text")}
        assert {"Subtype", "Cell type", *subtypes} <= text
        palettes = json.loads(svg.with_suffix(".plot.json").read_text())["palettes"]
        assert palettes["state"] == {s: full_states[s] for s in subtypes}
        assert palettes["cell_type"] == (full_types if len(subtypes) > 1 else {"Blood": full_types["Blood"]})
        if name == "cell-composition":
            data = json.loads(svg.with_suffix(".data.json").read_text())["tables"]["composition"]
            assert [row["fraction"] for row in data] == [1 / 8]
