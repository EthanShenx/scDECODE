from types import SimpleNamespace

import numpy as np
import pytest

from experiments.panel_selection import panel_frontier, panel_stability, solve_panel
from scdecode.panels import (
    direct_attribution,
    evaluate_panel,
    evaluate_reporter_contrast,
    reconstruct_reporters,
)


@pytest.fixture
def decomposition():
    delta = np.array([2.0, 1.0, 2.0, 3.0, 3.0, 0.0])
    composition = np.array([-1.0, 2.0, 0.0, -1.0, 1.0, 0.0])
    return SimpleNamespace(
        delta=delta,
        metric=SimpleNamespace(
            owners=((), (0,), (1,), (0, 1), (2,), (1, 2)),
            families=("occupancy", "mean", "mean", "dependence", "mean", "dependence"),
        ),
        source_vectors={"composition": composition, "mean": delta - composition},
    )


def test_masked_contributions_preserve_signs_and_close(decomposition):
    coverage = evaluate_panel(decomposition, [1, 0, 1])
    assert coverage.genes == (0, 1)
    assert coverage.overall.retained == 14.0
    assert coverage.overall.molecular == 23.0
    assert coverage.overall.full == 27.0
    assert coverage.overall.molecular_fraction == pytest.approx(14 / 23)
    assert coverage.overall.direct_ceiling == pytest.approx(23 / 27)
    assert coverage.signed_source_energy["composition"] == -1.0
    assert sum(coverage.signed_source_energy.values()) == coverage.overall.retained
    assert sum(coverage.full_signed_source_energy.values()) == coverage.overall.full

    attribution = direct_attribution(decomposition, [0, 1])
    assert attribution.retained.tolist() == [False, True, True, True, False, False]
    assert attribution.gene_energy == {0: 5.5, 1: 8.5}
    assert attribution.gene_source_energy["composition"] == {0: 0.5, 1: -1.5}
    for gene in coverage.genes:
        total = sum(values[gene] for values in attribution.gene_source_energy.values())
        assert total == pytest.approx(attribution.gene_energy[gene])


def test_minimum_panel_and_frontier_respect_edge_ownership(decomposition):
    target = {"family:dependence": 1.0}
    assert evaluate_panel(decomposition, (0,)).targets["family:dependence"].retained == 0.0
    solved = solve_panel(decomposition, target)
    assert solved.status == "optimal"
    assert solved.genes == (0, 1)
    assert solved.objective == solved.bound == 2.0
    assert solved.relative_gap == 0.0
    assert solve_panel(decomposition, target, candidate_genes=(0, 2)).status == "infeasible"

    frontier = panel_frontier(decomposition, (0, 1, 2, 3), targets=("overall", "family:dependence"))
    assert [frontier[size].objective for size in frontier] == pytest.approx([0, 0, 14 / 23, 1])
    assert frontier[2].genes == (0, 1)
    assert frontier[3].genes == (0, 1, 2)


def test_null_and_nonmolecular_targets_report_unavailable(decomposition):
    assert solve_panel(decomposition, {"family:occupancy": 0.9}).status == "not_estimable"
    assert solve_panel(decomposition, {"overall": 0.9}, denominator="full").status == "infeasible"
    assert solve_panel(decomposition, {"overall": 0.0}).genes == ()
    assert panel_frontier(decomposition, (1,), targets=("family:occupancy",))[1].status == "not_estimable"
    assert panel_frontier(decomposition, (1,), candidate_genes=())[1].genes == ()


def test_stability_counts_attempts_and_gene_frequencies(decomposition):
    zero = SimpleNamespace(
        delta=np.zeros(6),
        metric=decomposition.metric,
        source_vectors={name: np.zeros(6) for name in decomposition.source_vectors},
    )
    stability = panel_stability((decomposition, decomposition, zero), {"family:dependence": 1.0})
    assert stability.attempted == 3
    assert stability.feasible == stability.certified == 2
    assert stability.statuses == {"optimal": 2, "not_estimable": 1}
    assert stability.selection_frequency == {0: 1, 1: 1, 2: 0}
    assert stability.mean_jaccard == 1.0


@pytest.fixture
def reporter_data():
    rng = np.random.default_rng(27)

    def split(n):
        group = np.arange(n) % 4
        design = np.eye(4)[group]
        signal = rng.normal(size=n)
        genes = np.column_stack((signal + group, group))
        targets = np.column_stack((2 * signal + group, -3 * signal + group**2))
        targets += rng.normal(scale=0.05, size=targets.shape)
        return genes, targets, design

    x, y, design = split(72)
    test_x, test_y, test_design = split(48)
    return (
        (x, y, test_x, test_y),
        dict(
            discovery_design=design,
            validation_design=test_design,
            discovery_ids=[f"train-{i}" for i in range(len(x))],
            validation_ids=[f"valid-{i}" for i in range(len(test_x))],
            input_genes=(0, 1),
            target_owners=((2, 3), ()),
            alpha=0.015,
            n_resamples=49,
        ),
    )


def test_independent_reporters_improve_on_covariate_only_baseline(reporter_data):
    args, kwargs = reporter_data
    trial = reconstruct_reporters(*args, **kwargs)
    assert trial.paired_sign_pvalue < 1e-6
    assert trial.relative_improvement > 0.98
    assert trial.mean_improvement_interval[0] > 0
    assert len(trial.donor_ids) == 48

    changed_targets = reconstruct_reporters(*args[:3], args[3] + 100.0, **kwargs)
    np.testing.assert_array_equal(changed_targets.panel_prediction, trial.panel_prediction)
    np.testing.assert_array_equal(changed_targets.baseline_prediction, trial.baseline_prediction)

    contrast_weights = np.tile([1.0, -1.0, -1.0, 1.0], 12) / 12
    contrast = evaluate_reporter_contrast(trial, contrast_weights)
    np.testing.assert_allclose(contrast.observed, contrast_weights @ args[3])
    assert contrast.fidelity > 0.98
    assert contrast.incremental_fidelity > 0


def test_reporter_groups_control_paired_replicate_independence(reporter_data):
    args, kwargs = reporter_data
    discovery_groups = [f"train-group-{i // 2}" for i in range(len(args[0]))]
    validation_groups = [f"valid-group-{i // 2}" for i in range(len(args[2]))]
    groups = dict(discovery_groups=discovery_groups, validation_groups=validation_groups)
    trial = reconstruct_reporters(*args, **kwargs, **groups)
    assert len(trial.donor_ids) == 24
    validation_groups[0] = discovery_groups[0]
    with pytest.raises(ValueError, match="biological replicates overlap"):
        reconstruct_reporters(*args, **kwargs, **groups)


def test_reporters_reject_overlapping_genes_and_unseen_covariates(reporter_data):
    args, kwargs = reporter_data
    with pytest.raises(ValueError, match="gene ownership must be disjoint"):
        reconstruct_reporters(*args, **(kwargs | {"target_owners": ((1, 3), ())}))
    unseen_train = np.column_stack((kwargs["discovery_design"], np.zeros(len(args[0]))))
    unseen_valid = np.column_stack((kwargs["validation_design"], np.ones(len(args[2]))))
    with pytest.raises(ValueError, match="unsupported in discovery"):
        reconstruct_reporters(*args, **(kwargs | {"discovery_design": unseen_train, "validation_design": unseen_valid}))


def test_reporters_allow_multifeature_panel_ownership(reporter_data):
    args, kwargs = reporter_data
    kwargs = kwargs | {"input_genes": None, "input_owners": ((0,), (0, 1))}
    trial = reconstruct_reporters(*args, **kwargs)
    assert trial.relative_improvement > 0.98
    with pytest.raises(ValueError, match="gene ownership must be disjoint"):
        reconstruct_reporters(*args, **(kwargs | {"target_owners": ((1, 3), ())}))


def test_group_membership_alone_does_not_improve_reporter_prediction(reporter_data):
    args, kwargs = reporter_data
    x = args[0][:, 1:]
    test_x = args[2][:, 1:]
    trial = reconstruct_reporters(x, args[1], test_x, args[3], **(kwargs | {"input_genes": (1,)}))
    assert trial.paired_sign_pvalue == 1.0
    assert trial.mean_improvement == 0.0
