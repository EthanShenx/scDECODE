import os

import numpy as np
import pandas as pd
import pytest

from scdecode.benchmarks import CAMO_REF, SINGIST_REF, benchmark_pseudobulk, run_camo, run_singist
from scdecode.estimate import UnsupportedDesign


@pytest.fixture
def matched_counts():
    rng = np.random.default_rng(42)
    rows = []
    counts = []
    genes = ("g1", "g2", "g3")
    for species, baseline, response in (("human", 0.0, [1.0, 0.5, 0.0]), ("mouse", 0.9, [-1.0, 0.5, 0.0])):
        for condition in (0, 1):
            for unit in range(12):
                age = 24 + unit % 6
                abundance = 5 + baseline + 0.1 * age + condition * np.asarray(response)
                counts.append(np.exp2(abundance + rng.normal(0.0, 0.04, 3)) - 1)
                rows.append({"species": species, "condition": condition, "age": age, "donor_id": f"{condition}-{unit}", "study": f"{species}-cohort"})
    return np.array(counts), pd.DataFrame(rows), genes


def _fit(data, profiles=None, **kwargs):
    counts, obs, genes = data
    return benchmark_pseudobulk(
        counts,
        obs if profiles is None else profiles,
        genes=genes,
        library_sizes=np.repeat(1e6, len(obs)),
        count_provenance="corrected",
        covariates=("age",),
        **kwargs,
    )


def test_matched_pseudobulk_removes_baseline_and_recovers_response(matched_counts):
    fit = _fit(matched_counts, gene_sets={"drivers": ("g1", "absent")})
    assert fit.species == ("human", "mouse")
    assert fit.log2_fold_change.loc["g1", "human"] == pytest.approx(1.0, abs=0.04)
    assert fit.log2_fold_change.loc["g1", "mouse"] == pytest.approx(-1.0, abs=0.04)
    assert fit.interaction.loc["g1", "log2_interaction"] == pytest.approx(2.0, abs=0.05)
    assert fit.interaction.loc["g1", "adjusted_pvalue"] < 0.001
    assert abs(fit.interaction.loc["g2", "log2_interaction"]) < 0.05
    assert fit.distances.loc["drivers", "genes"] == 1
    assert fit.distances.loc["drivers", "cosine_distance"] == pytest.approx(2.0)
    assert fit.count_provenance == "corrected"

    reverse = _fit(matched_counts, species=("mouse", "human"))
    np.testing.assert_allclose(reverse.interaction.log2_interaction, -fit.interaction.log2_interaction)
    np.testing.assert_allclose(reverse.interaction.pvalue, fit.interaction.pvalue)


def test_paired_design_records_independent_clusters(matched_counts):
    _, obs, _ = matched_counts
    paired = obs.assign(donor_id=obs.donor_id.str.split("-").str[1])
    fitted = _fit(matched_counts, paired)
    assert fitted.donor_support["human"] == {"control": 12, "disease": 12, "paired": 12, "clusters": 12}
    assert np.isfinite(fitted.standard_error.to_numpy()).all()
    absent_overlap = obs.assign(study=obs.species + obs.condition.astype(str))
    with pytest.raises(UnsupportedDesign):
        _fit(matched_counts, absent_overlap)


def test_raw_provenance_requires_integer_counts(matched_counts):
    counts, profiles, genes = matched_counts
    with pytest.raises(ValueError, match="Raw counts must be integer"):
        benchmark_pseudobulk(counts, profiles, genes=genes)


def test_optional_native_comparators_record_missing_runtime_and_design(matched_counts):
    _, obs, genes = matched_counts
    pseudobulk = _fit(matched_counts)
    camo = run_camo(pseudobulk, rscript="/missing/Rscript")
    assert camo.status == "not_run"
    assert camo.source_ref == CAMO_REF
    assert not camo.tables

    human = obs.species == "human"
    reference = pseudobulk.log2_cpm.loc[human].to_numpy()
    singist = run_singist(
        {"T": reference, "B": reference}, obs.loc[human], {"T": pseudobulk, "B": pseudobulk}, genes=genes,
        model_species="mouse", rscript="/missing/Rscript",
    )
    assert singist.status == "not_run"
    assert singist.source_ref == SINGIST_REF
    assert not singist.tables
    paired_obs = obs.loc[human].assign(donor_id=obs.loc[human, "donor_id"].str.split("-").str[1])
    invalid = run_singist({"T": reference, "B": reference}, paired_obs, {"T": pseudobulk, "B": pseudobulk}, genes=genes, model_species="mouse")
    assert invalid.status == "not_run"
    assert "independent donors" in invalid.message


@pytest.mark.skipif(not os.environ.get("SCDECODE_NATIVE_R_LIB"), reason="Pinned upstream R packages are optional.")
def test_native_synthetic_directional_benchmarks():
    library = os.environ["SCDECODE_NATIVE_R_LIB"]
    rng = np.random.default_rng(42)
    species = np.tile(np.repeat(["human", "mouse"], 15), 2)
    condition = np.repeat([0, 1], 30)
    opposed = np.r_[np.repeat(1.75, 12), np.zeros(36)]
    shared = np.r_[np.zeros(12), np.repeat(1.25, 12), np.zeros(24)]
    response = np.where(species[:, None] == "human", 1, -1) * opposed + shared
    profiles = pd.DataFrame({"species": species, "condition": condition, "donor_id": np.arange(60), "study": species})
    genes = [f"gene{i}" for i in range(48)]
    pathways = {"opposed": genes[:12], "shared": genes[12:24], "null": genes[24:]}
    fitted = {}
    for block, scale in [("T cells", 1.0), ("Myeloid", 0.65)]:
        log_counts = 4 + (species[:, None] == "mouse") * 0.3 + condition[:, None] * response * scale
        counts = np.rint(np.exp2(log_counts + rng.normal(size=(60, 48)) * 0.2))
        fitted[block] = benchmark_pseudobulk(counts, profiles, genes=genes, library_sizes=np.full(60, 1e6))

    camo = run_camo(fitted["T cells"], library=library, pathways=pathways, permutations=19)
    assert camo.status == "completed", camo.message
    scores = camo.tables["scores"].set_index("target")
    assert scores.loc["opposed", "d_score"] > 0.8
    assert scores.loc["shared", "c_score"] > 0.8
    assert scores.loc["null", "d_score"] < scores.loc["opposed", "d_score"]

    reference = species == "human"
    blocks = {name: block.log2_cpm.loc[reference].to_numpy() for name, block in fitted.items()}
    singist = run_singist(blocks, profiles.loc[reference], fitted, genes=genes, model_species="mouse", pathways=pathways, library=library, permutations=19)
    assert singist.status == "completed", (singist.message, singist.tables.get("scores"))
    scores = singist.tables["scores"].set_index("pathway")
    assert scores.loc["opposed", "recapitulation"] < -80
    assert scores.loc["shared", "recapitulation"] > 80
    assert scores.loc["null", "recapitulation"] == pytest.approx(0.0)
    assert set(singist.tables["genes"]["celltype"]) == {"T cells", "Myeloid"}
    assert set(singist.tables["genes"]["gene"]) == set(genes)
