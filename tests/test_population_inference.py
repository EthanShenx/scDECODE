"""Finite-sample projection, support, and split-donor correction regressions."""

from itertools import product

import numpy as np
import pytest
from scipy.stats import binom

from scdecode.population_inference import _bounded_means, _split_designs, infer_population


def _replicate(law, n=24):
    return np.broadcast_to(np.asarray(law), (n, *np.shape(law)))


def test_bounded_mean_inversion_covers_binomial_boundary_and_interior():
    n = 12
    outcomes = np.arange(n + 1)
    samples = (np.arange(n)[:, None] < outcomes[None, :]).astype(float)
    region = _bounded_means(samples, np.log(4 / .05))
    assert region.lo[0] == 0
    assert region.hi[0] == pytest.approx(1 - (.05 / 4) ** (1 / n))
    for p in (0., .002, .03, .29, .5, .93, 1.):
        inside = (region.lo <= p) & (p <= region.hi)
        assert binom.pmf(outcomes[inside], n, p).sum() >= .95
    # Same fraction, different observed donor precision.
    constant = np.tile(.5, 1000)
    binary = np.tile([0., 1.], 500)
    a = _bounded_means(constant, np.log(80)).hi
    b = _bounded_means(binary, np.log(80)).hi
    assert .5 < a < b


def test_zero_support_does_not_erase_other_coordinates_or_imply_structural_absence():
    n = 1000
    a0 = _replicate([[.85, 0], [.15, 0], [0, 0], [0, 0]], n)
    a1 = _replicate([[0, .15], [.85, 0], [0, 0], [0, 0]], n)
    structure = np.zeros((4, 4), dtype=bool)
    structure[:, -1] = True
    r = infer_population([(a0, a1, a1, a0)], list('xyzz'), [1.], structural_zeros=structure, split_repeats=2)
    bands = r['response_bands'][0]
    assert r['unresolved_states'] == [[2]]
    for mass in bands['arm_state_mass']:
        assert mass['upper'][2] > 0 and mass['upper'][3] == 0
    assert bands['species_response'][0]['state']['upper'][0] < 0
    assert r['energy_intervals']['type'][0] > 0
    assert r['energy_intervals']['molecular'][0] > 0
    assert r['energy_intervals']['total'][0] > 0
    per_state = bands['molecular_energy_by_state']
    assert per_state[0][0] > 0 and per_state[2][0] == 0 and per_state[2][1] > 0
    assert per_state[3] == [0, 0]
    split = bands['bias_reduced_molecular_by_state']
    assert split[0] > 0 and split[2] is None and split[3] == 0
    assert r['bias_reduced_energies']['molecular'] is None
    with pytest.raises(ValueError, match='structural zero'):
        infer_population([(a0, a1, a1, a0)], list('xyzz'), [1.], structural_zeros=~structure)


def test_singleton_outcome_has_no_molecular_uncertainty_at_undetected_states():
    a = _replicate([[1], [0]], 5)
    b = _replicate([[.5], [.5]], 5)
    r = infer_population([(a, b, b, a)], ['T', 'T'], [1.])
    assert r['energy_intervals']['molecular'] == pytest.approx([0, 0])
    assert r['bias_reduced_energies']['molecular'] == pytest.approx(0.)
    assert r['bias_reduced_energies']['type'] == pytest.approx(0.)


def test_equal_and_nonzero_hierarchical_energies_are_inside_the_region():
    outcomes = np.array([[3, 0], [2, 1], [1, 2], [0, 3]])
    rng = np.random.default_rng(130)
    params = rng.dirichlet(np.ones(12), size=4).reshape(4, 3, 4)
    from scdecode.population import _compare_stratum
    for null in (True, False):
        arm_p = [params[j] for j in ((0, 1, 0, 1) if null else range(4))]
        truth = _compare_stratum(np.stack(arm_p), ['a', 'a', 'b'], outcomes)['bounds']
        arms = [rng.dirichlet(50 * p.ravel(), size=48).reshape(-1, 3, 4) for p in arm_p]
        r = infer_population([arms], ['a', 'a', 'b'], [1.], outcomes=outcomes, split_repeats=2)
        for k, (lo, hi) in r['energy_intervals'].items():
            assert lo <= truth[k][0] + 1e-12 and hi >= truth[k][1] - 1e-12
            assert 0 <= lo <= hi <= 1
        e = r['bias_reduced_energies']
        assert e['total'] == pytest.approx(e['type'] + e['within_type'] + e['molecular'])
        assert e['molecular'] == pytest.approx(sum(e['molecular_' + k] for k in ('mean', 'second_order', 'higher_order')))


def test_pairs_stay_in_the_same_fold_and_unresolved_split_is_reported():
    ids = [[['p', 'q', 'r', 's'], ['q', 's', 'p', 'r'], ['b', 'c'], ['b', 'c']]]
    split = _split_designs(ids, np.random.default_rng(8))[0]
    left = dict(zip(ids[0][0], split[0]))
    assert list(split[1]) == [left[i] for i in ids[0][1]]
    assert list(split[2]) == list(split[3])
    a = _replicate([[.4, .3], [.1, .2]], 4)
    no = _replicate([[.6, .4], [0, 0]], 2)
    b = _replicate([[.3, .1], [.3, .3]], 2)
    r = infer_population([(a, a, no, b)], ['T', 'S'], [1.], donor_ids=ids, split_repeats=3)
    assert r['split_designs_used'] == 3
    assert r['bias_reduced_energies']['total'] is None
    assert r['bias_reduced_energies']['type'] is not None
    with pytest.raises(ValueError, match='distinct ID'):
        infer_population([(a, a, no, b)], ['T', 'S'], [1.], donor_ids=[[['x'] * 4, *ids[0][1:]]])


def test_split_cross_products_remove_quadratic_noise_under_equal_distributions():
    # Exhaustively integrate an iid Bernoulli source under exactly equal responses.
    # Every arm uses the same design and support. The half-vector distribution
    # is symmetric, so its independent cross-product has zero expectation.
    from scdecode.population_inference import _split_energies
    profiles = np.array([[[.8], [.2]], [[.2], [.8]]])
    fixed = np.tile(np.array([[[.5], [.5]]]), (2, 1, 1))
    signed, plugin = [], []
    ids = [[[(j, i) for i in range(2)] for j in range(4)]]
    for sample in product(range(2), repeat=4):
        b, d = profiles[list(sample[:2])], profiles[list(sample[2:])]
        arms = (fixed, b, fixed, d)
        result, splits, _ = _split_energies([arms], ids, np.arange(2), np.zeros((1, 4, 2), bool), [1.], {}, 1, 123)
        assert splits == 1
        signed.append(result['type'])
        qa, qb = (fixed[0] + b.mean(axis=0)) / 2, (fixed[0] + d.mean(axis=0)) / 2
        plugin.append(.5 * np.square(np.sqrt(qa) - np.sqrt(qb)).sum())
    assert np.mean(signed) == pytest.approx(0., abs=1e-14)
    assert min(signed) < 0
    assert np.mean(plugin) > .001


def test_partial_hellinger_extrema_against_free_simplex_completions():
    from scdecode.population import _completion_bounds, _h2
    # Every two-atom completion is determined by just one scalar.
    t = np.linspace(0., 1., 401)
    grid = np.column_stack((t, 1 - t))
    for u, v, alpha, beta in (([.49, .01], [.05, .95], .5, 0.),
                              ([.6, .4], [.1, .4], 0., .5),
                              ([.3, .2], [.1, .4], .5, .5),
                              ([0., 0.], [.8, .2], 1., 0.),
                              ([0., 0.], [0., 0.], 1., 1.)):
        left, right = np.array(u) + alpha * grid, np.array(v) + beta * grid
        h = _h2(left[:, None], right[None, :])
        assert _completion_bounds(np.array(u), np.array(v), alpha, beta) == pytest.approx([h.min(), h.max()], abs=2e-6)
    # Three distinct possible atoms, including one with a zero fixed mass.
    fixed = np.array([.1, 0., .9]); floor = np.array([.35, .15, 0.])
    completions = np.array([[i, j, 120 - i - j] for i in range(121) for j in range(121 - i)]) / 120
    h = _h2(fixed, floor + .5 * completions)
    assert _completion_bounds(fixed, floor, 0., .5) == pytest.approx([h.min(), h.max()], abs=1e-6)


def test_partial_conditional_lower_envelope_can_force_molecular_difference():
    from scdecode.population import _compare_stratum
    # State 0 has unidentified conditional expression in A1, measured support
    # in B0 at outcome 0, and fixed opposite-side expression at outcome 3.
    arm = np.zeros((4, 2, 4)); arm[:, 1, 0] = [.5, 1., .5, .5]
    arm[0, 0, 3] = arm[3, 0, 3] = arm[2, 0, 0] = .5
    outcomes = np.array([[3, 0], [2, 1], [1, 2], [0, 3]])
    detail = _compare_stratum(arm, ['T', 'T'], outcomes)
    expected = np.sqrt(.25 * .5) * np.array([1 - np.sqrt(.5), 1.])
    assert detail['molecular_bounds_by_state'][0] == pytest.approx(expected)
    assert detail['by_type']['T']['molecular_bounds'] == pytest.approx(expected)
    assert detail['bounds']['molecular'] == pytest.approx(expected)
    assert detail['bounds']['molecular_mean'] == pytest.approx(expected)
    observed = _compare_stratum(arm, ['T', 'T'], outcomes, details=False)
    for name, value in detail['bounds'].items():
        assert observed[name] == pytest.approx(value)
    # Thinned increments can share the same unobserved component. Envelopes
    # for each increment must contain every actual completion separately.
    from scdecode.molecular_sampling import molecular_resolution
    for free in np.random.default_rng(109).dirichlet(np.ones(4), size=200):
        a = np.array([.5, 0, 0, 0]) + .5 * free
        values = molecular_resolution(a, np.array([0., 0., 0., 1.]), outcomes)
        for key, field in [('molecular_mean', 'one_transcript'), ('molecular_second_order', 'second_transcript'),
                           ('molecular_higher_order', 'higher_order')]:
            estimate = values[field] * np.sqrt(.25 * .5)
            assert observed[key][0] - 1e-12 <= estimate <= observed[key][1] + 1e-12


def test_missing_arm_retains_known_half_of_transported_conditional_in_confidence_region():
    # State 0 is undetected in A1. The opposite-species control still forces
    # approximately half of A's transported mass onto the first outcome.
    arms = [_replicate(joint, 1000) for joint in (
        [[0, .5], [.5, 0]], [[0, 0], [1, 0]], [[.5, 0], [.5, 0]], [[0, .5], [.5, 0]])]
    result = infer_population([arms], ['T', 'T'], [1.], split_repeats=0)
    assert result['unresolved_states'] == [[0]]
    assert result['response_bands'][0]['molecular_energy_by_state'][0][0] > .01
