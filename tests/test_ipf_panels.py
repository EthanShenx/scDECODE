import json
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from experiments.ipf_decoders import run as archive_decoders
from experiments.ipf_panels import CORE, evaluate, freeze, roles_schema


def test_equal_budget_disjoint_external_panel_experiment(tmp_path,monkeypatch):
    monkeypatch.setenv("IPF_ALIQUOT_CACHE",str(tmp_path/"aliquots"))
    rng = np.random.default_rng(781)
    candidates = [f"gene{i:02}" for i in range(12)]
    all_genes = candidates + ["rep1", "rep2", "depth"]
    roles = {"candidates": candidates, "normalizers": ["depth"], "anchors": [],
             "reporter_modules": [["rep1", "rep2"]], "candidate_modules": [],
             "states": {"fibroblasts": ["fibroblasts"]}}
    paths = []
    for split in ("train", "test"):
        records, counts = [], []
        for species in ("human", "mouse"):
            for condition in (0, 1):
                for n in range(4):
                    donor = f"{split}-{species}-{condition}-{n}"
                    cells = 32
                    pop = rng.normal(0, .25)
                    effect = np.linspace(.05, .8, len(all_genes)) * condition * (1 if species == "human" else .3)
                    block = rng.poisson(np.exp(1 + pop + effect), size=(cells, len(all_genes)))
                    block[:, -1] = 10
                    counts.append(block)
                    records.extend((species, condition, donor, f"{split}-{species}", "fibroblasts", "fibroblasts")
                                   for _ in range(cells))
        obs = pd.DataFrame(records, columns=["species", "condition", "donor_id", "study", "cell_type", "state"])
        obs.index = [f"{split}-cell{i}" for i in range(len(obs))]
        path = tmp_path / f"{split}.h5ad"
        ad.AnnData(sparse.csr_matrix(np.vstack(counts)), obs=obs, var=pd.DataFrame(index=all_genes)).write_h5ad(path)
        paths.append(path)
    groups = ["pathA"]*6 + ["pathB"]*6
    members = pd.DataFrame({"gene": candidates, "pathway": groups})
    effects = pd.DataFrame({"gene": candidates, "human": np.arange(12.), "mouse": np.zeros(12),
                            "method": "pseudobulk", "cell_type": "fibroblasts"})
    native = pd.DataFrame({"pathway": ["pathA", "pathB"]*2, "method": ["CAMO"]*2+["singIST"]*2,
                           "cell_type": "fibroblasts", "value": [.3, .2, 100, 50]})
    lock = freeze(paths[0], roles, members, effects, native, sizes=(10,), repeats=1)
    lock = json.loads(json.dumps(lock, allow_nan=False))
    assert len(lock["panels"]) == 5
    for panel in lock["panels"]:
        assert panel["status"] == "frozen"
        assert len(panel["genes"]) == 10
        assert set(panel["genes"]) <= set(candidates)
    locked = tmp_path / "lock.json"
    locked.write_text(json.dumps(lock))
    args = SimpleNamespace(discovery=paths[0],lock=locked,archive=tmp_path/"ridge.npz",test=None,seed=43,
                           output=tmp_path/"heldout_errors.tsv")
    archive_decoders(args)
    args.test = paths[1]
    archive_decoders(args)
    error_rows = pd.read_table(args.output)
    assert len(error_rows) == 16*len(CORE)
    assert np.isfinite(error_rows.reporter_mse).all()
    summary, result = evaluate(lock, *paths, draws=2, workers=2)
    assert summary["decision"] == "descriptive_uncalibrated"
    assert all(row["status"] == "scored" for row in result["panels"])
    assert all(row["E"] >= 0 and row["E0"] >= 0 for row in result["panels"])
    assert len(result["paired_primary"]) == 4
    assert all(row["lower"] is None for row in result["paired_primary"])
    assert {r["method"] for r in result["state_gains"]} == set(CORE)
    with pytest.raises(ValueError, match="biological unit"):
        evaluate(lock, paths[0], paths[0], draws=0)
    with pytest.raises(ValueError, match="disjoint"):
        roles_schema(dict(roles, anchors=["rep1"]))
