import numpy as np
import pandas as pd
import pytest

from experiments.ipf_rankings import METHODS, discovery_scores, evaluate


def test_pathway_adapters_average_before_absolute_and_keep_undefined_scores():
    universe = pd.DataFrame({"cell_type": ["mac", "mac"], "pathway": ["P", "Q"]})
    weights = pd.DataFrame({
        "pathway": ["P", "P", "Q", "Q"], "gene": ["a", "b", "a", "c"], "weight": [.5]*4})
    effects = pd.DataFrame({
        "method": ["scDECODE"]*2, "cell_type": ["mac"]*2, "gene": ["a", "b"],
        "human": [3., -3.], "mouse": [1., -1.]})
    native = pd.DataFrame({
        "cell_type": ["mac", "mac"], "pathway": ["P", "P"], "method": ["CAMO", "singIST"],
        "value": [-.2, 150.]})
    scores = discovery_scores(universe, weights, effects, native).set_index(["method", "pathway"])
    assert scores.loc[("scDECODE", "P"), "score"] == 0
    assert scores.loc[("CAMO", "P"), "score"] == -.2
    assert scores.loc[("singIST", "P"), "score"] == 50
    assert scores.loc[("scDECODE", "Q"), "status"] == "incomplete_registered_gene_effects"
    assert scores.loc[("pseudobulk", "P"), "status"] == "missing_method_output"
    with pytest.raises(ValueError, match="equal weights"):
        discovery_scores(universe, weights.assign(weight=.25), effects, native)


def test_replication_ranks_and_influence_use_animals_as_units():
    universe = pd.DataFrame({"cell_type": ["mac"]*4, "pathway": list("pqrs")})
    predictions = []
    for method in METHODS:
        for j, pathway in enumerate("pqrs"):
            score = 3-j if method == "CAMO" else j
            predictions.append((method, "mac", pathway, score))
    scores = pd.DataFrame(predictions, columns=["method", "cell_type", "pathway", "score"])
    observations = []
    for species in ("human", "mouse"):
        for condition in (0, 1):
            for i in range(3):
                for j, pathway in enumerate("pqrs"):
                    value = 2 + i*.05 + condition*j*(species == "human")
                    observations.append((species, species, f"{condition}-{i}", condition, "mac", pathway, value))
    donors = pd.DataFrame(observations, columns=["study", "species", "donor_id", "condition",
                                                "cell_type", "pathway", "value"])
    tables, summary = evaluate(universe, scores, donors, draws=3, min_pathways=3)
    np.testing.assert_allclose(tables["targets"].target, np.arange(4), atol=1e-12)
    paired = tables["paired_comparisons"].set_index("comparator")
    assert paired.loc["CAMO", "difference"] == pytest.approx(2)
    assert paired.loc["pseudobulk", "difference"] == pytest.approx(0)
    assert paired.lower.isna().all()
    assert tables["leave_one_mouse_out"].status.eq("lost_target_support").all()
    assert summary["decision"] == "superiority_criterion_unmet"
    assert summary["draws_valid"] == 3
    # A missing native method must not disappear from coverage or from the decision.
    incomplete, audit = evaluate(universe, scores.loc[scores.method != "singIST"], donors, draws=3, min_pathways=3)
    assert not audit["coverage_pass"]
    assert audit["decision"] == "inconclusive_four_way_rankings_unavailable"
    assert incomplete["accuracy"].query("method == 'singIST'").registered_coverage.eq(0).all()
    by_pair = incomplete["paired_comparisons"].set_index("comparator")
    assert by_pair.loc["CAMO","valid_draws"] == 3
    assert by_pair.loc["singIST","valid_draws"] == 0
