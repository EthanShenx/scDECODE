import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad
from scipy import sparse

from scdecode.pipeline import (
    UNRESOLVED_STATE,
    UNRESOLVED_TYPE,
    prepare_atlas_inputs,
    run_moment_anndata,
)


REGISTRY = pd.DataFrame({
    "ortholog_id": ["gene1", "gene2", "size", "anchor"],
    "human": ["h1", "h2", "hsize", "hanchor"],
    "mouse": ["m1", "m2", "msize", "manchor"],
})


def _datasets(donors=3, discovery_cases=False):
    result = []
    for index, prefix in enumerate(("h", "m")):
        rows = []
        counts = []
        for condition in (0, 1):
            for donor in range(donors):
                for cell in range(8):
                    rows.append(("skin", f"{condition}-{donor}", condition, "keratinocyte", "basal"))
                    anchor = 15 if discovery_cases and condition and cell == 7 and donor < 2 else 1
                    counts.append([3 + condition * index + cell % 2, 3 + cell % 4, 5, anchor])
        var = pd.DataFrame(index=[prefix + gene for gene in ("1", "2", "size", "anchor")])
        obs = pd.DataFrame(rows, columns=["study", "donor_id", "condition", "cell_type", "state"])
        obs.index = obs.index.astype(str)
        result.append(AnnData(X=sparse.csr_matrix(counts), obs=obs, var=var))
    return result


def _fit_args():
    return {
        "molecular_genes": ["gene1", "gene2"], "normalization_genes": ["size"],
        "modules": [("gene1", "gene2")], "summary_options": {"min_cells": 4, "chunk_size": 9},
        "fit_options": {"references": (0.5,)},
    }


def test_anndata_fixed_axes_keep_unresolved_and_report_qc(tmp_path):
    human, mouse = _datasets()
    mouse.obs.loc["2", "state"] = "foreign"
    mouse.obs.loc["3", "cell_type"] = "foreign"
    mouse.X[4, 2] = 0
    path = tmp_path / "mouse.h5ad"
    mouse.write_h5ad(path)
    backed = read_h5ad(path, backed="r")
    try:
        result = run_moment_anndata(
            human, backed, REGISTRY, state_levels={"keratinocyte": ["basal"]}, **_fit_args()
        )
    finally:
        backed.file.close()
    assert result.summaries.counts.sum() == human.n_obs + mouse.n_obs - 1
    assert result.qc.excluded_zero_depth.sum() == 1
    assert result.cell_obs[1].loc["2", "state"] == UNRESOLVED_STATE
    assert result.cell_obs[1].loc["3", "cell_type"] == UNRESOLVED_TYPE
    assert result.fit.schema.genes == ("gene1", "gene2")
    assert result.fit.primary.energy > 0


def test_learned_states_freeze_discovery_and_exclude_its_units():
    human, mouse = _datasets(donors=4, discovery_cases=True)
    train = {(species, f"{condition}-{unit}") for species in ("human", "mouse")
             for condition in (0, 1) for unit in (0, 1)}
    human.X[-1, 3] = 100
    result = run_moment_anndata(
        human, mouse, REGISTRY, anchor_genes=["anchor"], learn_states=True,
        discovery_units=train, min_donors=2, **_fit_args()
    )
    assert result.discovery_fit is not None
    assert result.state_dictionary is not None
    assert result.fit.metric is result.discovery_fit.metric
    assert any("novel_shared" in state for state in result.state_dictionary.labels_by_type["keratinocyte"])
    retained = set(zip(result.summaries.obs.species, result.summaries.obs.donor_id))
    assert len(retained) == 8
    assert retained.isdisjoint(train)
    assert str(result.cell_obs[0].iloc[-1].state).endswith("::unresolved")


def test_anndata_rejects_gene_role_overlap_and_untrained_learning():
    human, mouse = _datasets()
    with pytest.raises(ValueError, match="disjoint"):
        run_moment_anndata(human, mouse, REGISTRY, anchor_genes=["gene1"], **_fit_args())
    with pytest.raises(ValueError, match="discovery units"):
        run_moment_anndata(human, mouse, REGISTRY, anchor_genes=["anchor"], learn_states=True, **_fit_args())


def test_prepare_atlas_explicit_mapping_preserves_source_and_unresolved():
    libraries = {}
    metadata = []
    manifest = []
    for species, prefix in (("human", "h"), ("mouse", "m")):
        for condition in (0, 1):
            library = prefix + str(condition)
            libraries[library] = AnnData(
                X=sparse.csr_matrix([[1], [2]]),
                obs=pd.DataFrame(index=["bc1", "bc2"]), var=pd.DataFrame(index=["id"])
            )
            metadata.extend([(library, "bc1", prefix + "_original", "S"), (library, "bc2", "???", "X")])
            manifest.append((library, species, "study", library, condition, True))
    metadata = pd.DataFrame(metadata, columns=["library_id", "barcode", "cell_type", "state"])
    manifest = pd.DataFrame(manifest, columns=[
        "library_id", "species", "study", "donor_id", "condition", "treatment_verified"
    ])
    types = pd.DataFrame({
        "species": ["human", "mouse"], "source_cell_type": ["h_original", "m_original"],
        "cell_type": ["keratinocyte", "keratinocyte"]
    })
    states = types.drop(columns="cell_type").assign(source_state="S", state="basal")
    prepared = prepare_atlas_inputs(
        libraries, metadata, manifest, cell_type_map=types, state_map=states, min_donors_per_arm=1
    )
    assert prepared.audit.ready
    mouse = prepared.datasets["mouse"]
    assert list(mouse.obs.cell_type) == ["keratinocyte", UNRESOLVED_TYPE] * 2
    assert list(mouse.obs.state) == ["basal", UNRESOLVED_STATE] * 2
    assert list(mouse.obs.source_cell_type) == ["m_original", "???"] * 2
