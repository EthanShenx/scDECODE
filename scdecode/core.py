"""Shared-reference transport and decomposition of labelled transcriptome features."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property, wraps
from itertools import combinations
from math import isqrt
from numbers import Integral
from os import getenv

import numpy as np
from numpy.typing import ArrayLike, NDArray

_gft_to_correlation_rust = None
if getenv("FAST_ANYTHING_DISABLE") != "1":
    try:
        from .fa_scdecode_core_gft_to_correlation import gft_to_correlation as _gft_to_correlation_rust
    except ImportError:
        pass

_DEFAULT_FLOAT_ERRORS = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}


FloatArray = NDArray[np.float64]
SOURCES = ("composition", "state", "mean", "variability", "dependence")


@dataclass(frozen=True)
class Schema:
    """Common ordered type, state, ortholog and correlation-module indices."""

    types: tuple[str, ...]
    states: tuple[tuple[str, ...], ...]
    genes: tuple[str, ...]
    modules: tuple[tuple[int, ...], ...]
    supported: tuple[bool, ...]

    def __post_init__(self) -> None:
        if not self.types or len(set(self.types)) != len(self.types):
            raise ValueError("Types must be nonempty and unique.")
        if len(self.types) != len(self.states) or any(
            not states or len(set(states)) != len(states) for states in self.states
        ):
            raise ValueError("Each type needs a nonempty set of unique state labels.")
        if len(set(self.genes)) != len(self.genes):
            raise ValueError("Gene identifiers must be unique.")
        if len(self.supported) != self.n_states:
            raise ValueError("Molecular support is required for each flattened state.")
        module_genes = tuple(gene for module in self.modules for gene in module)
        if (
            any(not 1 <= len(module) <= 32 for module in self.modules)
            or len(set(module_genes)) != len(module_genes)
            or any(
                not isinstance(gene, Integral) or gene < 0 or gene >= len(self.genes)
                for gene in module_genes
            )
        ):
            raise ValueError("Correlation modules must be disjoint sets of 1–32 gene indices.")

    @cached_property
    def n_states(self) -> int:
        return sum(map(len, self.states))

    @cached_property
    def flat_states(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (cell_type, state)
            for cell_type, states in zip(self.types, self.states, strict=True)
            for state in states
        )

    @cached_property
    def edges(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (module[col], module[row])
            for module in self.modules
            for row, col in zip(*np.tril_indices(len(module), -1), strict=True)
        )


@dataclass(frozen=True)
class Parameters:
    """Arm parameters or signed responses in their corresponding coordinates."""

    type_mass: FloatArray
    state_mass: tuple[FloatArray, ...]
    mean: FloatArray
    log_sd: FloatArray
    dependence: FloatArray


def project_simplex(value: ArrayLike) -> FloatArray:
    """Euclidean projection of a finite nonempty vector to the unit simplex."""
    vector = np.asarray(value, dtype=float)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("Simplex projection needs a finite nonempty vector.")
    if (vector >= 0).all() and np.isclose(vector.sum(), 1, atol=1e-14, rtol=0):
        return vector.copy()
    # Translating every entry by a constant leaves the projection unchanged.
    centered = vector - vector.max()
    ordered = np.sort(centered)[::-1]
    cumulative = np.cumsum(ordered) - 1.0
    counts = np.arange(1, len(ordered) + 1)
    last = np.flatnonzero(ordered > cumulative / counts)[-1]
    result = np.maximum(centered - cumulative[last] / counts[last], 0)
    return result / result.sum()


def correlation_to_gft(correlation: ArrayLike) -> FloatArray:
    """Generalized Fisher chart, in row-major strict lower triangular order."""
    matrix = np.asarray(correlation, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T, atol=1e-10, rtol=0)
        or not np.allclose(np.diag(matrix), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("The GFT needs a finite symmetric correlation matrix.")
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    if np.any(eigenvalues <= 0):
        raise ValueError("The GFT needs a positive-definite correlation matrix.")
    logarithm = (eigenvectors * np.log(eigenvalues)) @ eigenvectors.T
    return logarithm[np.tril_indices(len(matrix), -1)]


def gft_to_correlation(
    values: ArrayLike,
    size: int | None = None,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 500,
) -> FloatArray:
    """Invert the generalized Fisher chart using the diagonal fixed point.

    Archakov and Hansen (2021), doi:10.3982/ECTA16910, establish the unique
    diagonal for which the matrix exponential is a correlation matrix.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("GFT coordinates must be a finite vector.")
    if size is None:
        size = (1 + isqrt(1 + 8 * values.size)) // 2
    if size < 1 or size * (size - 1) // 2 != values.size:
        raise ValueError("GFT coordinate count is incompatible with matrix size.")
    if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError("GFT inversion needs positive convergence settings.")
    if size == 1:
        return np.ones((1, 1))
    if size == 2:
        rho = np.tanh(values[0])
        if abs(rho) >= 1:
            raise ValueError("Transported correlation is numerically singular.")
        return np.array([[1.0, rho], [rho, 1.0]])

    logarithm = np.zeros((size, size))
    lower = np.tril_indices(size, -1)
    logarithm[lower] = values
    logarithm += logarithm.T
    diagonal = np.diag_indices(size)
    for _ in range(max_iterations):
        spectrum, basis = np.linalg.eigh(logarithm)
        # Scaling the exponential by a scalar leaves the correlation unchanged.
        shift = spectrum[-1]
        exponential_root = basis * np.exp((spectrum - shift) / 2)
        diagonal_scaled = np.einsum("ij,ij->i", exponential_root, exponential_root)
        if np.any(diagonal_scaled <= 0):
            raise ValueError("GFT inversion exceeded numerical range.")
        log_diagonal = np.log(diagonal_scaled) + shift
        if np.max(np.abs(log_diagonal)) <= tolerance:
            scaled = exponential_root / np.sqrt(diagonal_scaled)[:, None]
            correlation = scaled @ scaled.T
            np.fill_diagonal(correlation, 1.0)
            try:
                np.linalg.cholesky(correlation)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Transported correlation is numerically singular.") from exc
            return correlation
        logarithm[diagonal] -= log_diagonal
    raise ValueError("GFT inversion did not converge.")


_gft_to_correlation_python = gft_to_correlation
if _gft_to_correlation_rust is not None:
    @wraps(_gft_to_correlation_python)
    def gft_to_correlation(
        values: ArrayLike,
        size: int | None = None,
        *,
        tolerance: float = 1e-10,
        max_iterations: int = 500,
    ) -> FloatArray:
        # scDECODE modules contain at most 32 genes. Keep Python coercion and
        # NumPy error handling for inputs outside the estimator's usual path.
        if (
            type(values) is np.ndarray
            and values.dtype == np.float64
            and values.ndim == 1
            and values.size <= 32 * 31 // 2
            and values.flags.aligned
            and (size is None or (type(size) is int and 1 <= size <= 32))
            and type(tolerance) is float and tolerance == 1e-10
            and type(max_iterations) is int and max_iterations == 500
            and np.geterr() == _DEFAULT_FLOAT_ERRORS
            and np.max(np.abs(values), initial=0.0) <= 1e6
        ):
            return _gft_to_correlation_rust(values, size)
        return _gft_to_correlation_python(values, size, tolerance=tolerance, max_iterations=max_iterations)


def _correlation_edges(
    dependence: FloatArray,
    modules: tuple[tuple[int, ...], ...],
    *,
    allow_missing: bool = False,
) -> FloatArray:
    correlations = np.empty_like(dependence)
    offset = 0
    for module in modules:
        lower = np.tril_indices(len(module), -1)
        stop = offset + len(lower[0])
        if stop > offset:
            for state, values in enumerate(dependence[:, offset:stop]):
                if allow_missing and np.isnan(values).any():
                    correlations[state, offset:stop] = np.nan
                else:
                    matrix = gft_to_correlation(values, len(module))
                    correlations[state, offset:stop] = matrix[lower]
        offset = stop
    return correlations


def covariance_from_charts(
    log_sd: ArrayLike,
    dependence: ArrayLike,
    modules: tuple[tuple[int, ...], ...],
) -> FloatArray:
    """Return the block-diagonal covariance for one state; omitted genes are singleton blocks."""
    log_sd = np.asarray(log_sd, dtype=float)
    dependence = np.asarray(dependence, dtype=float)
    if log_sd.ndim != 1 or not np.isfinite(log_sd).all():
        raise ValueError("Within-state log standard deviations must be a finite vector.")
    schema = Schema(
        ("type",), (("state",),), tuple(map(str, range(log_sd.size))), modules, (True,)
    )
    edges = schema.edges
    if dependence.shape != (len(edges),) or not np.isfinite(dependence).all():
        raise ValueError("Dependence coordinates are incompatible with correlation modules.")
    sd = _standard_deviations(log_sd)
    covariance = np.diag(sd**2)
    if edges:
        i, j = np.asarray(edges).T
        cross = sd[i] * sd[j] * _correlation_edges(dependence[None, :], modules)[0]
        covariance[i, j] = covariance[j, i] = cross
    return covariance


def _standard_deviations(log_sd: FloatArray) -> FloatArray:
    # Keep both standard deviations and their squares representable.
    lower = np.log(np.finfo(float).tiny) / 2
    upper = np.log(np.finfo(float).max) / 2
    if np.any((log_sd < lower) | (log_sd >= upper)):
        raise ValueError("A transported variance exceeded numerical range.")
    return np.exp(log_sd)


def _check_parameters(
    schema: Schema, parameters: Parameters, *, probability: bool, allow_missing: bool = False
) -> None:
    masses = (parameters.type_mass, *parameters.state_mass)
    lengths = (len(schema.types), *map(len, schema.states))
    if len(masses) != len(lengths) or any(
        block.shape != (length,) or not np.isfinite(block).all()
        for block, length in zip(masses, lengths, strict=True)
    ):
        raise ValueError("Type or state mass has an incorrect shape or nonfinite values.")
    if probability and any(
        np.any(block < 0) or not np.isclose(block.sum(), 1, atol=1e-10, rtol=0)
        for block in masses
    ):
        raise ValueError("Type and state masses must lie on their respective simplexes.")
    supported = np.asarray(schema.supported, dtype=bool)
    for name, width in (
        ("mean", len(schema.genes)),
        ("log_sd", len(schema.genes)),
        ("dependence", len(schema.edges)),
    ):
        block = getattr(parameters, name)
        if block.shape != (schema.n_states, width):
            raise ValueError(f"{name} has an incorrect shape.")
        valid = ~np.isinf(block[supported]) if allow_missing else np.isfinite(block[supported])
        if not valid.all():
            raise ValueError(f"{name} has an incorrect shape or nonfinite supported values.")


def reference(a: Parameters, b: Parameters, weight: float = 0.5) -> Parameters:
    """Average two controls, assigning `weight` to `a` in each coordinate system."""
    if not 0 <= weight <= 1:
        raise ValueError("Reference weight must be between zero and one.")

    def combine(x: FloatArray, y: FloatArray) -> FloatArray:
        return weight * x + (1 - weight) * y

    return Parameters(
        combine(a.type_mass, b.type_mass),
        tuple(combine(x, y) for x, y in zip(a.state_mass, b.state_mass, strict=True)),
        combine(a.mean, b.mean),
        combine(a.log_sd, b.log_sd),
        combine(a.dependence, b.dependence),
    )


def difference(
    disease: Parameters,
    control: Parameters,
    transport: str = "absolute",
    *,
    pseudocount: float = 1e-6,
) -> Parameters:
    """Disease-minus-control response with absolute or smoothed log-ratio masses."""
    _check_transport(transport, pseudocount)

    def mass_response(x: FloatArray, y: FloatArray) -> FloatArray:
        if transport == "absolute":
            return x - y
        if np.any(x < 0) or np.any(y < 0):
            raise ValueError("Log-ratio transport needs nonnegative masses.")
        result = np.log(x + pseudocount) - np.log(y + pseudocount)
        return result - result.mean()

    return Parameters(
        mass_response(disease.type_mass, control.type_mass),
        tuple(
            mass_response(x, y)
            for x, y in zip(disease.state_mass, control.state_mass, strict=True)
        ),
        disease.mean - control.mean,
        disease.log_sd - control.log_sd,
        disease.dependence - control.dependence,
    )


def _check_transport(transport: str, pseudocount: float) -> None:
    if transport not in {"absolute", "logratio"}:
        raise ValueError("Transport must be 'absolute' or 'logratio'.")
    if not np.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError("Probability pseudocount must be positive and finite.")


@dataclass(frozen=True)
class ProjectionChanges:
    """L1 mass changes caused by simplex projection, by type and by state simplex."""

    composition: float
    state: tuple[float, ...]


def transport_response(
    ref: Parameters,
    response: Parameters,
    transport: str = "absolute",
    *,
    pseudocount: float = 1e-6,
) -> tuple[Parameters, ProjectionChanges]:
    """Apply an estimated disease response to the common reference coordinates."""
    _check_transport(transport, pseudocount)

    def mass_transport(base: FloatArray, change: FloatArray) -> tuple[FloatArray, float]:
        if transport == "logratio":
            # Remove the same smoothing added by difference on an unshifted reference.
            log_weight = np.log(base + pseudocount) + change
            exp_weight = np.exp(log_weight - np.max(log_weight))
            smoothed = exp_weight / exp_weight.sum()
            candidate = smoothed * (1 + len(base) * pseudocount) - pseudocount
        else:
            candidate = base + change
        projected = project_simplex(candidate)
        return projected, float(np.abs(candidate - projected).sum())

    type_mass, type_change = mass_transport(ref.type_mass, response.type_mass)
    state_transports = tuple(
        mass_transport(base, change)
        for base, change in zip(ref.state_mass, response.state_mass, strict=True)
    )
    transported = Parameters(
        type_mass,
        tuple(mass for mass, _ in state_transports),
        ref.mean + response.mean,
        ref.log_sd + response.log_sd,
        ref.dependence + response.dependence,
    )
    return transported, ProjectionChanges(type_change, tuple(x for _, x in state_transports))


def _conditional_features(
    schema: Schema,
    parameters: Parameters,
    edge_mask: tuple[bool, ...] | None,
    correlations: FloatArray | None = None,
    *,
    allow_missing: bool = False,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    support = np.asarray(schema.supported, dtype=bool)
    if correlations is None:
        correlations = _correlation_edges(
            parameters.dependence[support], schema.modules, allow_missing=allow_missing
        )
    if edge_mask is not None:
        correlations = correlations[:, np.asarray(edge_mask, dtype=bool)]
    return parameters.mean[support], parameters.log_sd[support], correlations


def _weighted_coordinates(
    schema: Schema,
    parameters: Parameters,
    edge_mask: tuple[bool, ...] | None,
    correlations: FloatArray | None = None,
) -> FloatArray:
    mass = np.concatenate(
        [p * q for p, q in zip(parameters.type_mass, parameters.state_mass, strict=True)]
    )
    roots = np.sqrt(mass)
    roots_supported = roots[np.asarray(schema.supported, dtype=bool), None]
    conditional = _conditional_features(schema, parameters, edge_mask, correlations)
    return np.concatenate([roots, *((roots_supported * family).ravel() for family in conditional)])


@dataclass(frozen=True)
class Metric:
    """Frozen metric on joint occupancy and conditional molecular summaries."""

    schema: Schema
    weights: FloatArray
    owners: tuple[tuple[int, ...], ...]
    families: tuple[str, ...]
    edge_mask: tuple[bool, ...] | None = None

    @classmethod
    def from_controls(
        cls,
        schema: Schema,
        control_params: Parameters | Iterable[Parameters],
        *,
        scale_floor: float = 0.1,
        family_weights: Mapping[str, float] | None = None,
        edge_mask: ArrayLike | None = None,
    ) -> Metric:
        """Use Hellinger occupancy and donor-scaled state-conditional features.

        Conditional coordinates are divided by their control-donor sample standard
        deviation, floored in their own units. Unobserved coordinates use the floor.
        Each molecular family is averaged within state and weighted by state mass.
        Optional family weights replace the default relative weights before normalization.
        """
        if not np.isfinite(scale_floor) or scale_floor <= 0:
            raise ValueError("Metric scale floor must be positive and finite.")
        controls = (control_params,) if isinstance(control_params, Parameters) else tuple(control_params)
        if not controls:
            raise ValueError("At least one control parameter vector is required.")
        edges = schema.edges
        selected_edges = None
        if edge_mask is not None:
            mask = np.asarray(edge_mask)
            if mask.shape != (len(edges),) or mask.dtype.kind != "b":
                raise ValueError("Metric edge mask needs one Boolean per schema edge.")
            selected_edges = tuple(map(bool, mask))
            edges = tuple(edge for edge, selected in zip(edges, selected_edges, strict=True) if selected)
        supported_count = sum(schema.supported)
        molecular_width = supported_count * (2 * len(schema.genes) + len(edges))
        means = np.zeros(molecular_width)
        centered_squares = np.zeros(molecular_width)
        sample_counts = np.zeros(molecular_width, dtype=int)
        for control in controls:
            _check_parameters(schema, control, probability=True, allow_missing=True)
            values = np.concatenate([
                block.ravel() for block in _conditional_features(schema, control, selected_edges, allow_missing=True)
            ])
            observed = np.isfinite(values)
            residual = values[observed] - means[observed]
            sample_counts[observed] += 1
            means[observed] += residual / sample_counts[observed]
            centered_squares[observed] += residual * (values[observed] - means[observed])
        deviations = np.sqrt(np.maximum(centered_squares, 0) / np.maximum(sample_counts - 1, 1))
        if not np.isfinite(deviations).all():
            raise ValueError("Control coordinate scales exceeded numerical range.")
        scales = np.concatenate([np.ones(schema.n_states), np.maximum(deviations, scale_floor)])
        mono = tuple((g,) for g in range(len(schema.genes))) * supported_count
        owners = ((),) * schema.n_states + mono + mono + edges * supported_count
        families = (
            ("occupancy",) * schema.n_states
            + ("mean",) * len(mono)
            + ("variability",) * len(mono)
            + ("dependence",) * (len(edges) * supported_count)
        )
        per_state = {"occupancy": 2, "mean": len(schema.genes), "variability": len(schema.genes), "dependence": len(edges)}
        nominal = {"occupancy": 1 / 3, "mean": 1 / 3, "variability": 1 / 6, "dependence": 1 / 6}
        if not edges:
            nominal["variability"] = 1 / 3
        family_weights = {} if family_weights is None else dict(family_weights)
        if any(name not in nominal for name in family_weights):
            raise ValueError("Unknown metric feature family.")
        relative = {name: family_weights.get(name, nominal[name]) for name in dict.fromkeys(families)}
        if any(not np.isfinite(weight) or weight < 0 for weight in relative.values()):
            raise ValueError("Metric family weights must be finite and nonnegative.")
        total = sum(relative.values())
        if total <= 0 or not np.isfinite(total):
            raise ValueError("At least one represented metric family needs a positive weight.")
        multipliers = np.array([np.sqrt(relative[name] / total / per_state[name]) for name in families])
        weights = multipliers / scales
        if not np.isfinite(weights).all():
            raise ValueError("Metric weights exceeded numerical range.")
        weights.setflags(write=False)
        return cls(schema, weights, owners, families, selected_edges)

    def embed(self, schema: Schema, parameters: Parameters) -> FloatArray:
        """Return weighted coordinates; squared Euclidean distance is metric energy."""
        if schema != self.schema:
            raise ValueError("Parameters must use the same schema as the frozen metric.")
        _check_parameters(schema, parameters, probability=True)
        result = self.weights * _weighted_coordinates(schema, parameters, self.edge_mask)
        if not np.isfinite(result).all():
            raise ValueError("Metric features exceeded numerical range.")
        return result


@dataclass(frozen=True)
class Decomposition:
    metric: Metric
    delta: FloatArray
    source_vectors: dict[str, FloatArray]
    energy: float
    signed_contributions: dict[str, float]
    signed_shares: dict[str, float] | None
    component_energies: dict[str, float]
    interactions: dict[tuple[str, str], float]
    factorial_interactions: dict[tuple[str, ...], FloatArray]
    projection_changes: tuple[ProjectionChanges, ProjectionChanges]


def decompose(
    schema: Schema,
    metric: Metric,
    ref: Parameters,
    response_a: Parameters,
    response_b: Parameters,
    transport: str = "absolute",
    *,
    pseudocount: float = 1e-6,
) -> Decomposition:
    """Recompose all hybrids and attribute A−B by exact vector Shapley averaging.

    Factorial interactions are mixed A−B differences averaged uniformly over
    nonmember factors. Pairwise energy interactions are twice the inner products
    of the Shapley vectors. Both are expressed in the frozen metric.
    """
    if schema != metric.schema:
        raise ValueError("Decomposition requires the metric's frozen schema.")
    _check_parameters(schema, ref, probability=True)
    transported = []
    changes = []
    for response in (response_b, response_a):
        _check_parameters(schema, response, probability=False)
        parameters, projection = transport_response(ref, response, transport, pseudocount=pseudocount)
        _check_parameters(schema, parameters, probability=True)
        transported.append(parameters)
        changes.append(projection)

    return _decompose_transported(schema, metric, transported[1], transported[0], (changes[1], changes[0]))


def _decompose_transported(schema, metric, a, b, projection_changes):
    """Evaluate the 32 hybrids once on a pair of transported profiles in A, B order."""
    if schema != metric.schema:
        raise ValueError("Decomposition requires the metric's frozen schema.")
    transported = (b, a)
    fields = ("type_mass", "state_mass", "mean", "log_sd", "dependence")
    n_hybrids = 1 << len(fields)
    support = np.asarray(schema.supported, dtype=bool)
    _standard_deviations(a.log_sd[support])
    _standard_deviations(b.log_sd[support])
    correlations = (
        _correlation_edges(b.dependence[support], schema.modules),
        _correlation_edges(a.dependence[support], schema.modules),
    )
    hybrid = np.empty((n_hybrids, len(metric.weights)))
    for mask in range(n_hybrids):
        parameters = Parameters(*(getattr(transported[(mask >> bit) & 1], field) for bit, field in enumerate(fields)))
        hybrid[mask] = metric.weights * _weighted_coordinates(
            schema, parameters, metric.edge_mask, correlations[(mask >> 4) & 1]
        )
    if not np.isfinite(hybrid).all():
        raise ValueError("A hybrid feature vector exceeded numerical range.")

    delta = hybrid[-1] - hybrid[0]
    source_vectors = {source: np.zeros_like(delta) for source in SOURCES}
    factorial_interactions = {}
    for order in range(1, len(SOURCES) + 1):
        for terms in combinations(range(len(SOURCES)), order):
            names = tuple(SOURCES[bit] for bit in terms)
            # Take axis differences before averaging. This also makes a factor
            # with identical A/B coordinates exactly zero in floating point.
            contrast = hybrid.reshape((2,) * len(SOURCES) + (len(delta),))
            for bit in terms:
                # Increasing bit order removes axes from the right to the left.
                axis = len(SOURCES) - 1 - bit
                contrast = np.take(contrast, 1, axis=axis) - np.take(contrast, 0, axis=axis)
            effect = contrast.reshape(-1, len(delta)).mean(axis=0)
            if order > 1:
                factorial_interactions[names] = effect
            if order % 2 == 1:
                for name in names:
                    source_vectors[name] += effect * (2.0 ** (1 - order) / order)

    energy = float(delta @ delta)
    if not np.isfinite(energy):
        raise ValueError("Discordance energy exceeded numerical range.")
    contributions = {name: float(vector @ delta) for name, vector in source_vectors.items()}
    component_energies = {name: float(vector @ vector) for name, vector in source_vectors.items()}
    interactions = {
        (i, j): float(2 * (source_vectors[i] @ source_vectors[j]))
        for i, j in combinations(SOURCES, 2)
    }
    if (
        not np.isfinite([*contributions.values(), *component_energies.values(), *interactions.values()]).all()
        or any(not np.isfinite(effect).all() for effect in factorial_interactions.values())
    ):
        raise ValueError("A source contribution or interaction exceeded numerical range.")
    return Decomposition(
        metric=metric,
        delta=delta,
        source_vectors=source_vectors,
        energy=energy,
        signed_contributions=contributions,
        signed_shares={name: value / energy for name, value in contributions.items()} if energy > 0 else None,
        component_energies=component_energies,
        interactions=interactions,
        factorial_interactions=factorial_interactions,
        projection_changes=projection_changes,
    )
