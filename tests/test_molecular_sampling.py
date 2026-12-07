import json
from itertools import product
from math import comb

import numpy as np
import pytest
from scipy import sparse
from scipy.stats import multivariate_hypergeom

from scdecode.molecular_sampling import (
    donor_molecular_summary,
    molecular_resolution,
    thinning_kernel,
    transcript_law,
)


def test_same_draw_law_as_direct_urn_sampling_and_sparse_inputs():
    counts = np.array([[3, 4, 6, 1], [0, 1, 0, 0], [9, 0, 3, 4]])
    dense = transcript_law(counts, [2, 0], depth=3, normalization_columns=[1])
    other = transcript_law(sparse.csr_matrix(counts), [2, 0], depth=3, normalization_columns=[1])
    assert np.array_equal(dense.eligible, [True, False, True])
    assert np.array_equal(dense.library_sizes, [13, 1, 12])
    assert np.array_equal(dense.probabilities, other.probabilities)
    assert np.all(dense.probabilities[~dense.eligible] == 0)
    for row in np.flatnonzero(dense.eligible):
        exact = multivariate_hypergeom.pmf(dense.outcomes, dense.category_counts[row], 3)
        np.testing.assert_allclose(dense.probabilities[row], exact)
    full = transcript_law(counts, [2, 0], depth=3)
    assert np.array_equal(full.library_sizes, counts.sum(axis=1))
    assert np.array_equal(full.category_counts[:, -1], counts[:, [1, 3]].sum(axis=1))
    np.testing.assert_allclose(full.probabilities.sum(axis=1), full.eligible)


def test_standard_depth_removes_different_library_sizes_in_expectation():
    # Integrate over the observed binomial library before and after standardizing depth.
    projected = []
    for total in (3, 5, 24):
        x = np.arange(total + 1)
        counts = np.column_stack((x, total-x))
        law = transcript_law(counts, [0], depth=3)
        p = 0.3
        frequencies = np.array([comb(total, int(i)) * p**i * (1-p)**(total-i) for i in x])
        projected.append(frequencies @ law.probabilities)
    np.testing.assert_allclose(projected[0], projected[1], atol=1e-14)
    np.testing.assert_allclose(projected[0], projected[2], atol=1e-14)


def test_factorial_covariance_is_unbiased_under_multinomial_sampling():
    # Two latent compositions, independently 1/4 or 3/4 with equal probability.
    total = 3
    x = np.arange(total + 1)
    marginal = np.mean([[comb(total, int(i)) * p**i * (1-p)**(total-i) for i in x]
                        for p in (0.25, 0.75)], axis=0)
    expected = np.zeros(3)
    for a, b in product(x, repeat=2):
        law = transcript_law([[a, total-a], [b, total-b]], [0], depth=3)
        summary = donor_molecular_summary(law)
        expected += marginal[a] * marginal[b] * np.array([
            summary.mean[0], summary.residual_covariance[0, 0], summary.sampling_covariance[0, 0]
        ])
    np.testing.assert_allclose(expected, [0.5, 0.0625, 0.0625])


def test_uncertainty_changes_with_cell_count_and_matches_explicit_jackknife():
    counts = np.array([[7, 1, 2], [1, 6, 3], [2, 1, 7], [3, 4, 3], [4, 1, 5], [0, 1, 0]])
    counts[:-1] *= 10
    law = transcript_law(counts, [0, 1], depth=3)
    result = donor_molecular_summary(law)
    assert (result.n_cells, result.n_eligible) == (6, 5)
    valid = np.flatnonzero(law.eligible)
    jack = np.stack([donor_molecular_summary(law.subset(valid[valid != i])).residual_covariance for i in valid])
    np.testing.assert_allclose(result.residual_covariance_se, np.sqrt(4/5 * np.square(jack-jack.mean(axis=0)).sum(axis=0)))
    two = donor_molecular_summary(transcript_law(np.repeat(counts, 2, axis=0), [0, 1], depth=3))
    np.testing.assert_allclose(result.mean, two.mean)
    assert np.all(two.mean_se < result.mean_se)
    assert np.any(two.probability_se < result.probability_se)
    assert np.isfinite(result.correlation[0, 1]) and np.isfinite(result.correlation_se[0, 1])
    singleton = donor_molecular_summary(law.subset(valid[:1]))
    assert np.isnan(singleton.residual_covariance).all()
    empty = donor_molecular_summary(law.subset(~law.eligible))
    assert empty.n_eligible == 0 and np.isnan(empty.mean).all()
    assert json.loads(json.dumps(empty.to_dict(), allow_nan=False))["mean"] == [None, None]


def test_full_law_retains_discrepancy_beyond_equal_means_and_covariances():
    law = transcript_law([[3, 0]], [0], depth=3)
    # Opposite signs of the third finite difference give the same first two factorial moments.
    i = law.outcomes[:, 0]
    left = np.array([0.25, 0, 0.75, 0])[i]
    right = np.array([0, 0.75, 0, 0.25])[i]
    components = molecular_resolution(left, right, law.outcomes)
    np.testing.assert_allclose([components["one_transcript"], components["second_transcript"],
                                components["higher_order"], components["total"]], [0, 0, 1, 1], atol=1e-14)
    kernel = thinning_kernel(law.outcomes, 2)
    np.testing.assert_allclose(np.asarray(kernel.sum(axis=1)).ravel(), 1)
    np.testing.assert_allclose(left @ kernel, right @ kernel)
    stacked = molecular_resolution(np.stack([left, right]), np.stack([right, right]), law.outcomes)
    np.testing.assert_allclose(stacked["higher_order"], [1, 0])


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_molecular_resolution_adds_to_full_law_for_random_subprobabilities(depth):
    law = transcript_law([[5, 2, 3, 1]], [0, 1, 2], depth=depth)
    rng = np.random.default_rng(442)
    p, q = rng.dirichlet(np.ones(len(law.outcomes)), size=2)
    pieces = molecular_resolution(0.3*p, 0.8*q, law.outcomes)
    np.testing.assert_allclose(sum(pieces[k] for k in ("one_transcript", "second_transcript", "higher_order")),
                               0.5 * np.sum((np.sqrt(0.3*p) - np.sqrt(0.8*q))**2))
    assert min(pieces.values()) >= 0
    if depth < 3:
        assert pieces["higher_order"] == 0


@pytest.mark.parametrize("bad", [-1, 0.5, np.nan, np.inf, 1j])
def test_rejects_invalid_raw_umi_counts(bad):
    with pytest.raises(ValueError, match="integer UMI"):
        transcript_law([[0, 1], [bad, 5]], [0])


def test_rejects_unknown_depth_or_duplicate_denominator_or_oversized_law():
    with pytest.raises(ValueError, match="positive integers"):
        transcript_law([[1, 3]], [0], depth=1.5)
    with pytest.raises(ValueError, match="disjoint"):
        transcript_law([[1, 3]], [0], normalization_columns=[0])
    with pytest.raises(ValueError, match="requires 4 outcomes"):
        transcript_law([[1, 3]], [0], max_outcomes=3)


def test_transport_contrast_matches_latent_mixture_moments_and_zero_variance_boundary():
    from scipy.stats import multinomial
    from scdecode.molecular_sampling import transported_moment_contrast

    outcomes = transcript_law([[4, 0, 0]], [0, 1], depth=3).outcomes
    p, q = np.array([0.2, 0.6, 0.2]), np.array([0.7, 0.1, 0.2])
    single = multinomial.pmf(outcomes, n=3, p=p)
    mixture = (single + multinomial.pmf(outcomes, n=3, p=q)) / 2
    moments = transported_moment_contrast(mixture, single, outcomes)
    second = (np.outer(p, p) + np.outer(q, q))[:2, :2] / 2
    latent_cov = np.outer(p-q, p-q)[:2, :2] / 4
    mu = (p+q)[:2] / 2
    np.testing.assert_allclose(moments["left"]["factorial_second"], second)
    np.testing.assert_allclose(moments["left"]["residual_covariance"], latent_cov)
    np.testing.assert_allclose(moments["left"]["sampling_variance"], (mu - np.diag(second))/3)
    np.testing.assert_allclose(moments["left"]["residual_dispersion"], np.diag(latent_cov)/(mu*(1-mu)))
    np.testing.assert_allclose(moments["left"]["correlation"], [[1, -1], [-1, 1]])
    np.testing.assert_allclose(moments["left_minus_right"]["mean"], (q-p)[:2]/2)
    assert np.isnan(moments["right"]["correlation"]).all()
    assert np.isnan(moments["left_minus_right"]["correlation"]).all()
    deterministic = (outcomes == [1, 1, 1]).all(axis=1).astype(float)
    negative = transported_moment_contrast(deterministic, mixture, outcomes)
    assert negative["left"]["residual_covariance"][0, 0] < 0
    assert np.isnan(negative["left"]["correlation"]).all()


def test_transport_depth_one_and_nonestimable_resample_precision():
    from scdecode.molecular_sampling import resampled_moment_contrast_se, transported_moment_contrast

    data = transcript_law([[3, 1]], [0], depth=1)
    p = data.probabilities[0]
    q = np.array([0.5, 0.5])
    absent = np.full_like(q, np.nan)
    results = [transported_moment_contrast(np.stack((v, q)), np.stack((q, w)), data.outcomes)["left_minus_right"]
               for v, w in ((p, p), (q, absent))]
    se = resampled_moment_contrast_se(results, results[0])
    assert np.isnan(results[0]["factorial_second"]).all()
    np.testing.assert_allclose(se["contrast_se"]["mean"][0, 0], np.std([0.25, 0], ddof=1))
    assert np.isnan(se["contrast_se"]["mean"][1, 0])
    assert se["valid_draws"]["mean"].tolist() == [[2], [1]]


def test_population_propagates_cell_resamples_to_supported_transported_contrasts():
    import pandas as pd
    from scdecode.population import DonorPopulation, compare_donor_populations

    outcomes = transcript_law([[1, 2]], [0], depth=3).outcomes
    states = (("type", "seen"), ("type", "undetected"))
    obs = pd.DataFrame({"donor_id": range(4), "condition": [0, 0, 1, 1]})
    basis = np.eye(4)
    joint = np.zeros((4, 2, 4))
    joint[:, 0] = basis[1]
    draws = np.repeat(joint[None], 2, axis=0)
    draws[0, 2:, 0] = basis[2]
    left = DonorPopulation("A", obs, states, joint, cell_replicates=draws)
    right = DonorPopulation("B", obs, states, joint, cell_replicates=np.tile(joint, (2, 1, 1, 1)))
    mapping = compare_donor_populations(left, right, outcomes=outcomes, confidence=None)["mappings"]["annotated"]
    diagnostics = mapping["strata"][0]["transported_moments"]["left_minus_right"]
    assert diagnostics["mean"] == [[0.0], [None]]
    precision = mapping["conditional_cell_precision"]["strata"][0]
    assert precision["valid_draws"]["mean"] == [[2], [0]]
    expected = abs(outcomes[2, 0] - outcomes[1, 0]) / (6 * np.sqrt(2))
    np.testing.assert_allclose(precision["contrast_se"]["mean"][0][0], expected)
    assert precision["contrast_se"]["mean"][1] == [None]
