from dataclasses import replace
from itertools import permutations, product

import numpy as np
import pytest
from numpy.testing import assert_allclose

import scdecode.core as core
from scdecode.core import (
    SOURCES,
    Metric,
    Parameters,
    Schema,
    correlation_to_gft,
    covariance_from_charts,
    decompose,
    difference,
    gft_to_correlation,
    project_simplex,
    reference,
    transport_response,
)


FIELDS = ("type_mass", "state_mass", "mean", "log_sd", "dependence")


@pytest.fixture
def case():
    schema = Schema(
        ("A", "B"), (("low", "high"), ("high",)), ("g0", "g1", "g2"), ((0, 1, 2),),
        (True, True, True),
    )
    control = Parameters(
        np.array([0.6, 0.4]),
        (np.array([0.2, 0.8]), np.array([1.0])),
        np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 0.5], [1.5, 0.2, 0.1]]),
        np.array([[0.2, 0.1, -0.4], [-0.25, 0.5, 0.1], [0.0, 0.1, 0.4]]),
        np.array([[0.1, -0.2, 0.05], [0.2, 0.1, 0.1], [0.05, 0.0, -0.2]]),
    )
    disease = Parameters(
        np.array([0.5, 0.5]),
        (np.array([0.3, 0.7]), np.array([1.0])),
        control.mean + np.array([[-0.2, 0.11, 0.0], [0.0, 0.1, 0.3], [-0.12, 0.1, 0.43]]),
        control.log_sd + np.array([[0.3, 0.2, -0.1], [-0.5, -0.2, 0.0], [0.0, 0.2, -0.1]]),
        control.dependence + np.array([[0.4, 0.0, 0.1], [-0.2, -0.1, -0.1], [0.0, 0.2, 0.4]]),
    )
    return schema, control, disease


def test_gft_roundtrip_and_indefinite_scalar_fisher_transport():
    ref = np.full((3, 3), 0.7) + np.eye(3) * 0.3
    zero = np.eye(3)
    disease = zero.copy()
    disease[1, 2] = disease[2, 1] = -0.8
    lower = np.tril_indices(3, -1)
    bad_coordinates = np.tanh(np.arctanh(ref[lower]) + np.arctanh(disease[lower]))
    invalid = np.eye(3)
    invalid[lower] = bad_coordinates
    invalid += np.tril(invalid, -1).T
    assert np.linalg.det(invalid) < 0

    assert_allclose(gft_to_correlation(correlation_to_gft(ref)), ref, atol=1e-10)
    transported = correlation_to_gft(ref) + correlation_to_gft(disease)
    correlation = gft_to_correlation(transported)
    covariance = covariance_from_charts(np.log([1.0, 2.0, 3.0]), transported, ((0, 1, 2),))
    assert np.linalg.eigvalsh(correlation).min() > 0
    assert np.linalg.eigvalsh(covariance).min() > 0
    assert_allclose(np.diag(covariance), [1, 4, 9])
    assert_allclose(correlation_to_gft(correlation), transported, atol=1e-9)
    assert_allclose(gft_to_correlation([np.arctanh(0.3)]), [[1, 0.3], [0.3, 1]])


@pytest.mark.skipif(core._gft_to_correlation_rust is None, reason="Optional Rust extension is unavailable")
def test_rust_gft_matches_python_bits():
    random = np.random.default_rng(42)
    coordinates = [np.empty(0), np.array([-0.0]), np.array([0.0, -0.0, 0.0])]
    coordinates += [random.normal(0, 0.2, n * (n - 1) // 2) for n in (3, 8, 32)]
    for values in coordinates:
        original = core._gft_to_correlation_python(values)
        native = core._gft_to_correlation_rust(values)
        assert native.shape == original.shape and native.dtype == original.dtype
        assert native.tobytes() == original.tobytes()
        assert native.flags.writeable


def test_every_hybrid_matches_admissible_moments_and_shapley(case):
    schema, control, disease = case
    metric = Metric.from_controls(schema, control)
    result = decompose(schema, metric, control, difference(disease, control), difference(control, control))
    hybrids = {}
    for bits in product((0, 1), repeat=len(SOURCES)):
        parameters = Parameters(*(getattr((control, disease)[bit], field) for bit, field in zip(bits, FIELDS)))
        hybrids[bits] = metric.embed(schema, parameters)
        mass = np.concatenate([p * q for p, q in zip(parameters.type_mass, parameters.state_mass)])
        covariances = np.array([
            covariance_from_charts(ln_sd, z, schema.modules)
            for ln_sd, z in zip(parameters.log_sd, parameters.dependence)
        ])
        assert np.linalg.eigvalsh(covariances).min() > 0
        weighted_mean = mass @ parameters.mean
        second = covariances + np.einsum("ni,nj->nij", parameters.mean, parameters.mean)
        mixture = np.einsum("n,nij->ij", mass, second) - np.outer(weighted_mean, weighted_mean)
        assert np.linalg.eigvalsh(mixture).min() > 0
        i, j = np.array(schema.edges).T
        roots = np.sqrt(mass)
        sd = np.exp(parameters.log_sd)
        weighted = np.concatenate((
            roots,
            (roots[:, None] * parameters.mean).ravel(),
            (roots[:, None] * parameters.log_sd).ravel(),
            (roots[:, None] * covariances[:, i, j] / (sd[:, i] * sd[:, j])).ravel(),
        )) * metric.weights
        assert_allclose(hybrids[bits], weighted, atol=1e-12)

    direct = np.zeros((len(SOURCES), len(metric.weights)))
    paths = list(permutations(range(len(SOURCES))))
    for path in paths:
        bits = [0] * len(SOURCES)
        for player in path:
            before = hybrids[tuple(bits)]
            bits[player] = 1
            direct[player] += (hybrids[tuple(bits)] - before) / len(paths)
    assert_allclose(result.delta, hybrids[(1,) * len(SOURCES)] - hybrids[(0,) * len(SOURCES)])
    assert_allclose(list(result.source_vectors.values()), direct, atol=1e-12)
    assert_allclose(sum(result.source_vectors.values()), result.delta, atol=1e-12)
    assert_allclose(sum(result.signed_contributions.values()), result.energy, atol=1e-12)
    assert_allclose(sum(result.signed_shares.values()), 1.0)
    assert_allclose(sum(result.component_energies.values()) + sum(result.interactions.values()), result.energy)
    key = ("composition", "state")
    expected = sum(
        hybrids[(1, 1, *remaining)] - hybrids[(0, 1, *remaining)]
        - hybrids[(1, 0, *remaining)] + hybrids[(0, 0, *remaining)]
        for remaining in product((0, 1), repeat=3)
    ) / 8
    assert_allclose(result.factorial_interactions[key], expected, atol=1e-12)


def test_calibration_species_order_and_single_source_isolation(case):
    schema, control, disease = case
    other = replace(
        control, type_mass=np.array([0.8, 0.2]), mean=control.mean - 1.0,
        log_sd=control.log_sd * 0.3, dependence=control.dependence * 2.0,
    )
    common = reference(control, other)
    metric = Metric.from_controls(schema, (control, other))
    response = difference(disease, control)
    other_disease, _ = transport_response(other, response)
    result = decompose(schema, metric, common, response, difference(other_disease, other))
    assert_allclose(result.delta, 0, atol=1e-13)
    exact = decompose(schema, metric, common, response, response)
    assert exact.energy == 0 and exact.signed_shares is None

    zero = difference(control, control)
    for source, field in zip(SOURCES, FIELDS):
        single = replace(zero, **{field: getattr(response, field)})
        result = decompose(schema, metric, common, single, zero)
        assert result.energy > 0
        for name, vector in result.source_vectors.items():
            assert_allclose(vector, result.delta if name == source else 0, atol=1e-13)

    forward = decompose(schema, metric, common, response, zero)
    reverse = decompose(schema, metric, common, zero, response)
    assert_allclose(forward.delta, -reverse.delta)
    assert_allclose(list(forward.signed_shares.values()), list(reverse.signed_shares.values()))
    for terms, value in forward.factorial_interactions.items():
        assert_allclose(value, reverse.factorial_interactions[terms] * (-1) ** len(terms), atol=1e-12)


def test_gene_order_invariance(case):
    schema, control, disease = case
    order = np.array([2, 0, 1])
    reshuffled = replace(schema, genes=tuple(schema.genes[i] for i in order))

    def reorder(value):
        charts = [correlation_to_gft(gft_to_correlation(z)[np.ix_(order, order)]) for z in value.dependence]
        return replace(value, mean=value.mean[:, order], log_sd=value.log_sd[:, order], dependence=np.array(charts))

    original = decompose(
        schema, Metric.from_controls(schema, control), control,
        difference(disease, control), difference(control, control),
    )
    control, disease = reorder(control), reorder(disease)
    permuted = decompose(
        reshuffled, Metric.from_controls(reshuffled, control), control,
        difference(disease, control), difference(control, control),
    )
    assert_allclose(original.energy, permuted.energy, atol=1e-9)
    assert_allclose(list(original.signed_shares.values()), list(permuted.signed_shares.values()), atol=1e-9)


def test_probability_transport_and_projection_are_explicit(case):
    _, control, disease = case
    extreme = replace(control, type_mass=np.array([0.0, 1.0]))
    transported, projected = transport_response(extreme, difference(disease, control))
    assert_allclose(project_simplex([-0.1, 1.1]), [0, 1])
    assert_allclose(transported.type_mass, [0, 1])
    assert_allclose(projected.composition, 0.2)
    shifted, _ = transport_response(control, difference(extreme, control, "logratio"), "logratio")
    assert_allclose(shifted.type_mass, extreme.type_mass, atol=1e-12)


def test_supported_features_and_missing_donor_scales(case):
    schema, control, _ = case
    missing = replace(
        control, mean=control.mean * np.nan, log_sd=control.log_sd * np.nan,
        dependence=control.dependence * np.nan,
    )
    assert_allclose(
        Metric.from_controls(schema, [missing, control]).weights,
        Metric.from_controls(schema, control).weights,
    )
    with pytest.raises(ValueError, match="nonfinite supported"):
        Metric.from_controls(schema, control).embed(schema, missing)
    unsupported = replace(schema, supported=(False, False, False))
    metric = Metric.from_controls(unsupported, missing)
    assert metric.families == ("occupancy",) * 3
    assert metric.owners == ((), (), ())
    assert_allclose(metric.embed(unsupported, missing), metric.weights * np.sqrt([0.12, 0.48, 0.4]))
    assert_allclose(covariance_from_charts([0.5], [], ((0,),)), [[np.e]])


def test_conditional_means_follow_state_mass_and_use_disjoint_feature_families(case):
    schema, control, _ = case
    metric = Metric.from_controls(schema, control)
    changes = np.zeros_like(control.mean)
    changes[0] = 0.2
    changes[1] = 0.2
    changed_mean = replace(control, mean=control.mean + changes)
    result = decompose(
        schema, metric, control, difference(changed_mean, control), difference(control, control)
    )
    family = np.array(metric.families)
    assert_allclose(result.delta[family != "mean"], 0)
    state_energy = (result.delta[family == "mean"].reshape(schema.n_states, -1) ** 2).sum(axis=1)
    assert_allclose(state_energy, (1 / 3) * (0.2 / 0.1) ** 2 * np.array([0.12, 0.48, 0]))

    changed_sd = replace(control, log_sd=control.log_sd + changes)
    result = decompose(
        schema, metric, control, difference(changed_sd, control), difference(control, control)
    )
    assert_allclose(result.delta[family != "variability"], 0)
    assert result.energy > 0


def test_hellinger_weights_and_edge_mask(case):
    schema, control, _ = case
    metric = Metric.from_controls(schema, control, edge_mask=[False, True, False])
    families = np.array(metric.families)
    assert_allclose(metric.weights[families == "occupancy"], np.sqrt(1 / 6))
    assert tuple(owner for owner in metric.owners if len(owner) == 2) == (schema.edges[1],) * schema.n_states
    assert_allclose(metric.weights[families == "dependence"], np.sqrt(1 / 6) / 0.1)
    no_edges = Metric.from_controls(schema, control, edge_mask=[False, False, False])
    assert "dependence" not in no_edges.families
    assert_allclose(no_edges.weights[np.array(no_edges.families) == "variability"], np.sqrt(1 / 9) / 0.1)


def test_module_limit_and_nonrepresentable_transport_are_explicit(case):
    genes = tuple(f"g{i}" for i in range(33))
    with pytest.raises(ValueError, match="1–32"):
        Schema(("type",), (("state",),), genes, (tuple(range(33)),), (True,))
    schema, control, _ = case
    metric = Metric.from_controls(schema, control)
    changed = replace(control, log_sd=control.log_sd + 400.0)
    with pytest.raises(ValueError, match="transported variance"):
        decompose(schema, metric, control, difference(changed, control), difference(control, control))


def test_repeating_an_identical_coordinate_family_does_not_increase_its_weight():
    def energy(n):
        schema = Schema(("type",), (("state",),), tuple(f"G{i}" for i in range(2*n)),
                        tuple((2*i, 2*i+1) for i in range(n)), (True,))
        base = Parameters(np.ones(1), (np.ones(1),), np.zeros((1, 2*n)),
                          np.zeros((1, 2*n)), np.zeros((1, n)))
        changed = replace(base, dependence=np.full((1, n), .3))
        return decompose(schema, Metric.from_controls(schema, base), base,
                         difference(changed, base), difference(base, base)).energy

    assert_allclose(energy(1), energy(4))
