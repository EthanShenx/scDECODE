import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest

from scdecode import __version__, cli
from scdecode._runtime import rscript_command


@pytest.fixture
def config(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    rng = np.random.default_rng(4)
    paths = {}
    for species in ("human", "mouse"):
        directory = root / species
        directory.mkdir()
        path = directory / "counts.h5ad"
        obs = pd.DataFrame([
            {"donor_id": f"D{condition}{donor}", "condition": condition, "cell_type": "epithelium",
             "state": "basal", "study": "A"}
            for condition in (0, 1) for donor in range(3) for _ in range(24)
        ])
        obs.index = obs.index.map(str)
        matrix = rng.poisson(8, size=(len(obs), 3)).astype(float)
        matrix[:, 2] += 1
        anndata.AnnData(matrix, obs=obs, var=pd.DataFrame(index=["g1", "g2", "size"])).write_h5ad(path)
        paths[species] = str(path.relative_to(root))
    (root / "orthologs.tsv").write_text("ortholog_id\thuman\tmouse\ng1\tg1\tg1\ng2\tg2\tg2\nsize\tsize\tsize\n")
    config_path = root / "fit.json"
    config_path.write_text(json.dumps({
        "species": ["human", "mouse"],
        "datasets": paths,
        "orthologs": "orthologs.tsv",
        "analysis": {"molecular_genes": ["g1", "g2"], "normalization_genes": ["size"]},
    }))
    return config_path


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out == f"scdecode {__version__}\n"


def test_validate_and_fit_from_external_working_directory(config, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.main(["validate", str(config)])
    assert "Input structure is valid" in capsys.readouterr().out
    cli.main(["fit", str(config), "--no-bootstrap"])
    result = json.loads(Path("results/fit.json").read_text())
    assert result["method"] == "labelled_population_hellinger"
    table = capsys.readouterr().out
    assert "Discrepancy decomposition at the declared common resolution" in table
    assert "Donor-standardized share of captured cells by condition" in table
    assert "Change (pp)" in table and "donor interval (pp)" not in table
    changes = result["decomposition"]["cell_type_response"]
    assert {row["species"] for row in changes} == {"human", "mouse"}
    assert all(row["change_pp"] == pytest.approx(0.) for row in changes)
    assert all(row["finite_sample_interval_pp"] is None for row in changes)
    assert "Fitted H²" in table and "Share of total (%)" in table
    assert all(row["label"] in table for row in result["decomposition"]["rows"])
    assert result["mapping_bounds"]["total"][0] >= 0
    inputs = result["provenance"]["inputs"]
    assert inputs["anndata:human"]["filename"] == inputs["anndata:mouse"]["filename"] == "counts.h5ad"
    assert inputs["anndata:human"]["sha256"] != inputs["anndata:mouse"]["sha256"]
    assert not Path("results/fit.plot-data.json").exists()


def test_bad_config_explains_the_error_and_leaves_inputs_intact(config, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["fit", str(config), "--output", str(config)])
    assert stop.value.code == 2
    assert "Choose an output path separate from the configuration and input data" in capsys.readouterr().err
    original = json.loads(config.read_text())
    original["analysis"]["normlization_genes"] = []
    config.write_text(json.dumps(original))
    with pytest.raises(SystemExit) as stop:
        cli.main(["validate", str(config)])
    assert stop.value.code == 2
    error = capsys.readouterr().err
    assert "Invalid 'analysis' options" in error and "normlization_genes" in error
    assert "Traceback" not in error


def test_plot_bundle_uses_local_result_filename(config, tmp_path):
    settings = json.loads(config.read_text())
    config.write_text(json.dumps({**settings, "method": "moment"}))
    result = tmp_path / "output" / "analysis.json"
    cli.main(["fit", str(config), "--output", str(result), "--no-bootstrap"])
    bundle = json.loads(result.with_suffix(".plot-data.json").read_text())
    assert bundle["metadata"]["comparisons"]["human vs mouse"]["source"] == "analysis.json"


def test_doctor_handles_optional_missing_r(monkeypatch, capsys):
    monkeypatch.setattr(cli, "find_rscript", lambda _: None)
    monkeypatch.setenv("SCDECODE_RSCRIPT", "/specified/Rscript")
    assert rscript_command() == "/specified/Rscript"
    assert rscript_command("/override/Rscript") == "/override/Rscript"
    cli.main(["doctor"])
    assert "Rscript unavailable at /specified/Rscript" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        cli.main(["doctor", "--require-r"])
    assert stop.value.code == 2
    assert "Rscript unavailable" in capsys.readouterr().err


def test_population_config_runs_with_registered_support_and_separate_cell_precision(config, tmp_path, capsys):
    settings = json.loads(config.read_text())
    settings["comparison"] = "Joint law example"
    settings["analysis"].update(state_levels={"epithelium": ["basal"]}, depth=3, split_repeats=2, cell_draws=6)
    config.write_text(json.dumps(settings))
    result_path = tmp_path / "population.json"
    cli.main(["validate", str(config)])
    cli.main(["fit", str(config), "--output", str(result_path)])
    report = json.loads(result_path.read_text())
    assert "95% finite-sample H²" in capsys.readouterr().out
    assert report["method"] == "labelled_population_hellinger"
    assert report["comparison"] == "Joint law example"
    assert report["inference_status"]["status"] == "available"
    assert report["mapping_bounds"]["molecular"] == report["mapping_bounds"]["total"]
    assert len(report["simultaneous_intervals"]["total"]) == 2
    fitted = report["mappings"]["annotated"]
    assert fitted["conditional_cell_precision"]["draws"] == 6
    assert fitted["conditional_cell_precision"]["endpoint_se"]["molecular"][0] > 0
    assert fitted["inference"]["split_designs_used"] == 2
    assert not result_path.with_suffix(".plot-data.json").exists()

    cli.main(["fit", str(config), "--no-bootstrap", "--output", str(result_path)])
    report = json.loads(result_path.read_text())
    assert report["mappings"]["annotated"]["conditional_cell_precision"] is None
    assert report["inference_status"]["status"] == "available"


def test_default_python_entry_and_explicit_moment_selection(config):
    import scdecode as scd

    setup = cli._load_fit_config(config)
    with cli._fit_inputs(setup) as (datasets, genes):
        result = scd.run_anndata(*datasets, genes, **setup.analysis, cell_draws=0, confidence=None)
        assert result["method"] == "labelled_population_hellinger"
        legacy = scd.run_anndata(*datasets, genes, **setup.analysis, method="moment")
        assert legacy.fit.primary.energy >= 0
        with pytest.raises(ValueError, match="Choose 'population' or 'moment'"):
            scd.run_anndata(*datasets, genes, **setup.analysis, method="other")


def test_legacy_options_require_explicit_method(config):
    settings = json.loads(config.read_text())
    settings["analysis"]["fit_options"] = {"references": [.5]}
    config.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="top-level 'method' to 'moment'"):
        cli._load_fit_config(config)
