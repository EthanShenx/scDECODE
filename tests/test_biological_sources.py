"""Checks for the biological partition of the full within-state histogram H²."""

from itertools import product

import numpy as np
import pytest

from scdecode.biological_sources import BIOLOGICAL_SOURCES, biological_molecular_sources


def _paired_laws(score):
    # Both laws normalize with the same constant, hence pooled root weight
    # is constant and the Hellinger score equals the supplied contrast.
    score = np.asarray(score, float)
    assert abs(score.sum()) < 1e-14 and max(abs(score)) < 1
    left, right = (1 + score) ** 2, (1 - score) ** 2
    return left / left.sum(), right / right.sum()


@pytest.mark.parametrize(("contrast", "expected"), [
    ([-3, -1, 1, 3], "molecular_location"),
    ([1, -1, -1, 1], "molecular_dispersion"),
    ([-1, 3, -3, 1], "molecular_marginal_shape"),
])
def test_one_gene_polynomial_effects_and_exact_partition(contrast, expected):
    counts = np.arange(4)
    outcomes = np.column_stack((counts, 3 - counts))
    left, right = _paired_laws(0.1 * np.array(contrast))
    h2 = 0.5 * sum((np.sqrt(left) - np.sqrt(right)) ** 2)
    observed = biological_molecular_sources(left, right, outcomes)
    for term in ("molecular_location", "molecular_dispersion", "molecular_marginal_shape"):
        assert observed[term] == pytest.approx(h2 if term == expected else 0, abs=1e-14)
    assert observed["molecular_dependence"] == 0
    assert observed["molecular_variability"] == pytest.approx(
        observed["molecular_dispersion"] + observed["molecular_marginal_shape"])
    assert sum(observed[k] for k in BIOLOGICAL_SOURCES) == pytest.approx(h2)
    if expected == "molecular_marginal_shape":
        assert left @ counts == pytest.approx(right @ counts)
        assert left @ counts**2 == pytest.approx(right @ counts**2)


@pytest.mark.parametrize("n_genes", [2, 3])
def test_pure_joint_dependence_with_identical_single_gene_distributions(n_genes):
    genes = np.asarray(list(product([0, 1], repeat=n_genes)))
    outcomes = np.column_stack((genes, n_genes - genes.sum(axis=1)))
    left, right = _paired_laws(0.25 * (-1) ** genes.sum(axis=1))
    h2 = 0.5 * sum((np.sqrt(left) - np.sqrt(right)) ** 2)
    result = biological_molecular_sources(left, right, outcomes)
    assert result["molecular_location"] < 1e-25
    assert result["molecular_variability"] == 0
    assert result["molecular_dependence"] == pytest.approx(h2)
    if n_genes == 3:
        np.testing.assert_allclose((genes.T * left) @ genes, (genes.T * right) @ genes, atol=1e-14)


def test_joint_score_can_be_nonadditive_when_both_endpoints_factorize():
    genes = np.array(list(product([0, 1], repeat=2)))
    outcomes = np.column_stack((genes, 2 - genes.sum(axis=1)))
    # Both genes are independent Bernoulli variables within either endpoint.
    # Changing both marginals together creates interaction in the Hellinger score.
    left, right = [np.prod(np.where(genes == 1, p, 1 - p), axis=1) for p in (0.1, 0.8)]
    for law in (left, right):
        assert law @ genes.prod(axis=1) == pytest.approx(np.prod(law @ genes))
    sources = biological_molecular_sources(left, right, outcomes)
    assert sources["molecular_location"] == pytest.approx(147 / 295)
    assert sources["molecular_variability"] == 0
    assert sources["molecular_dependence"] == pytest.approx(1 / 590)
    assert sum(sources[k] for k in BIOLOGICAL_SOURCES) == pytest.approx(0.5)


def test_matches_weighted_regression_on_rank_deficient_support_and_swapping():
    rng = np.random.default_rng(5832)
    # The second gene duplicates the first on these observed outcomes.
    genes = np.array([(i, i, j) for i in range(4) for j in range(5)])
    outcomes = np.column_stack((genes, 10 - genes.sum(axis=1)))
    left, right = rng.dirichlet(np.ones(len(genes)), size=2)
    left[:3] = 0
    right[[0, 5, 7]] = 0
    left /= left.sum()
    right /= right.sum()
    weight = np.sqrt(left) + np.sqrt(right)
    difference = np.sqrt(left) - np.sqrt(right)
    designs = [np.column_stack((np.ones(len(genes)), genes)),
               np.column_stack((np.ones(len(genes)), genes, genes ** 2)),
               np.column_stack([genes[:, j] == k for j in range(3) for k in np.unique(genes[:, j])])]

    def energy(matrix):
        matrix = weight[:, None] * matrix
        fitted = matrix @ np.linalg.lstsq(matrix, difference, rcond=None)[0]
        return fitted @ fitted / 2

    mean, quadratic, marginal = [energy(x) for x in designs]
    full = difference @ difference / 2
    results = biological_molecular_sources(np.stack((left, right)), np.stack((right, left)), outcomes)
    expected = (mean, marginal - mean, full - marginal, quadratic - mean, marginal - quadratic)
    for key, value in zip((*BIOLOGICAL_SOURCES, "molecular_dispersion", "molecular_marginal_shape"), expected):
        np.testing.assert_allclose(results[key], [value, value], atol=1e-13)
    # Relabeling scored genes or reordering the histogram rows preserves each component.
    order = rng.permutation(len(genes))
    relabelled = biological_molecular_sources(left[order], right[order], outcomes[order][:, [2, 0, 1, 3]])
    for key in results:
        np.testing.assert_allclose(relabelled[key], results[key][0], atol=1e-12)


def test_degenerate_and_boundary_laws():
    one = biological_molecular_sources(np.ones(1), np.ones(1), np.array([[5]]))
    assert all(v == 0 for v in one.values())
    outcomes = np.eye(4, dtype=int)
    p, q = np.array([1., 0, 0, 0]), np.array([0., 0, 0, 1])
    for pair in ((p, q), (p, np.nextafter(p, np.ones(4)))):
        result = biological_molecular_sources(*pair, outcomes)
        h2 = 0.5 * np.square(np.sqrt(pair[0]) - np.sqrt(pair[1])).sum()
        assert result["molecular_location"] == h2
        assert result["molecular_variability"] == result["molecular_dependence"] == 0
    empty = biological_molecular_sources(np.empty((2, 0, 4)), np.empty((2, 0, 4)), outcomes)
    assert all(term.shape == (2, 0) for term in empty.values())
    with pytest.raises(ValueError, match="normalized"):
        biological_molecular_sources(p * 0.5, q, outcomes)
    with pytest.raises(ValueError, match="unique"):
        biological_molecular_sources(np.ones(2) / 2, np.ones(2) / 2, outcomes[[0, 0]])
