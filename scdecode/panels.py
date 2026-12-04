"""Direct molecular attribution and independent reporter reconstruction.

Direct panels retain coordinates of the metric-weighted estimand. They retain
an edge only when both endpoint genes are present. Reporter models have separate
outcomes and evaluate predictive agreement on independent biological replicates.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from numbers import Integral
from typing import TYPE_CHECKING, Generic, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack
from scipy.stats import binomtest

if TYPE_CHECKING:
    from .core import Decomposition

Gene = TypeVar("Gene", int, str)


@dataclass(frozen=True)
class EnergyCoverage:
    """Squared vector norm captured by a panel in the fixed metric."""

    retained: float
    molecular: float
    full: float

    @property
    def molecular_fraction(self) -> float | None:
        return self.retained / self.molecular if self.molecular else None

    @property
    def full_fraction(self) -> float | None:
        return self.retained / self.full if self.full else None

    @property
    def direct_ceiling(self) -> float | None:
        return self.molecular / self.full if self.full else None


@dataclass(frozen=True)
class DirectAttribution:
    """Selected contributions, with signed source terms in energy units.

    Values are indexed by original metric coordinate. An edge may appear under
    two genes in the gene summaries, with half its contribution assigned to each.
    Panel scoring always retains or excludes its entire coordinate.
    """

    retained: NDArray[np.bool_]
    coordinate_energy: NDArray[np.float64]
    coordinate_source_energy: dict[str, NDArray[np.float64]]
    gene_energy: dict[int, float]
    gene_source_energy: dict[str, dict[int, float]]


@dataclass(frozen=True)
class PanelCoverage(Generic[Gene]):
    genes: tuple[Gene, ...]
    targets: dict[str, EnergyCoverage]
    signed_source_energy: dict[str, float]
    full_signed_source_energy: dict[str, float]

    @property
    def overall(self) -> EnergyCoverage:
        return self.targets["overall"]

    @property
    def retained_signed_shares(self) -> dict[str, float] | None:
        """Panel contribution to each source share on the original denominator."""
        if self.overall.full == 0:
            return None
        return {name: value / self.overall.full for name, value in self.signed_source_energy.items()}


@dataclass(frozen=True)
class PanelSolution(Generic[Gene]):
    status: str
    coverage: PanelCoverage[Gene] | None
    objective: float | None
    bound: float | None
    relative_gap: float | None
    message: str

    @property
    def genes(self) -> tuple[Gene, ...] | None:
        return self.coverage.genes if self.coverage is not None else None


@dataclass(frozen=True)
class PanelStability(Generic[Gene]):
    selection_frequency: dict[Gene, float]
    mean_jaccard: float | None
    attempted: int
    feasible: int
    certified: int
    statuses: dict[str, int]
    coverage_fractions: dict[str, tuple[float | None, ...]] = field(default_factory=dict)


def _gene_set(genes: Iterable[int]) -> tuple[int, ...]:
    values = tuple(genes)
    if any(not isinstance(gene, Integral) or isinstance(gene, bool) or gene < 0 for gene in values):
        raise ValueError("Gene indices must be nonnegative integers.")
    return tuple(sorted({int(value) for value in values}))


def _panel_mask(owners: tuple[tuple[int, ...], ...], genes: tuple[int, ...]) -> NDArray[np.bool_]:
    selected = set(genes)
    return np.fromiter((bool(owner) and selected.issuperset(owner) for owner in owners), bool)


def _signed_coordinates(result: Decomposition) -> dict[str, NDArray[np.float64]]:
    return {name: result.delta * vector for name, vector in result.source_vectors.items()}


def _gene_totals(
    owners: tuple[tuple[int, ...], ...],
    values: NDArray[np.float64],
    genes: tuple[int, ...],
) -> dict[int, float]:
    totals = dict.fromkeys(genes, 0.0)
    selected = set(genes)
    for owner, value in zip(owners, values, strict=True):
        if owner and selected.issuperset(owner):
            for gene in owner:
                totals[gene] += float(value) / len(owner)
    return totals


def direct_attribution(result: Decomposition, genes: Iterable[int] | None = None) -> DirectAttribution:
    """Project molecular coordinates and attribute retained signed energy by gene."""
    owners = result.metric.owners
    gene_indices = _gene_set(gene for owner in owners for gene in owner) if genes is None else _gene_set(genes)
    retained = _panel_mask(owners, gene_indices)
    coordinate_energy = np.where(retained, np.square(result.delta), 0.0)
    source_energy = {
        name: np.where(retained, coordinate, 0.0) for name, coordinate in _signed_coordinates(result).items()
    }
    return DirectAttribution(
        retained=retained,
        coordinate_energy=coordinate_energy,
        coordinate_source_energy=source_energy,
        gene_energy=_gene_totals(owners, coordinate_energy, gene_indices),
        gene_source_energy={name: _gene_totals(owners, values, gene_indices) for name, values in source_energy.items()},
    )


def _target_energies(result: Decomposition) -> dict[str, NDArray[np.float64]]:
    energies = {"overall": np.square(result.delta)}
    energies.update({name: np.square(vector) for name, vector in result.source_vectors.items()})
    families = np.asarray(result.metric.families)
    for family in dict.fromkeys(result.metric.families):
        energies[f"family:{family}"] = np.where(families == family, energies["overall"], 0.0)
    return energies


def evaluate_panel(result: Decomposition, genes: Iterable[int]) -> PanelCoverage:
    """Measure full and molecular coverage and signed source terms in one metric."""
    gene_indices = _gene_set(genes)
    owners = result.metric.owners
    retained = _panel_mask(owners, gene_indices)
    molecular = np.fromiter(map(bool, owners), bool)
    signed = _signed_coordinates(result)
    return PanelCoverage(
        genes=gene_indices,
        targets={
            name: EnergyCoverage(float(energy[retained].sum()), float(energy[molecular].sum()), float(energy.sum()))
            for name, energy in _target_energies(result).items()
        },
        signed_source_energy={name: float(energy[retained].sum()) for name, energy in signed.items()},
        full_signed_source_energy={name: float(energy.sum()) for name, energy in signed.items()},
    )


@dataclass(frozen=True)
class _PanelProblem:
    candidates: tuple[int, ...]
    coefficients: NDArray[np.float64]
    edges: csr_matrix
    edge_lower: NDArray[np.float64]
    zero_targets: tuple[str, ...]


def _panel_problem(
    result: Decomposition,
    target_names: Sequence[str],
    candidate_genes: Iterable[int] | None,
    denominator: str,
) -> _PanelProblem:
    if denominator not in {"full", "molecular"}:
        raise ValueError("Choose a full or molecular coverage denominator.")
    owners = result.metric.owners
    known_genes = _gene_set(gene for owner in owners for gene in owner)
    candidates = known_genes if candidate_genes is None else _gene_set(candidate_genes)
    gene_columns = {gene: index for index, gene in enumerate(candidates)}
    pairs = tuple(sorted({tuple(sorted(owner)) for owner in owners if len(owner) == 2 and set(owner) <= gene_columns.keys()}))
    n_genes = len(candidates)
    owner_columns = {(gene,): index for gene, index in gene_columns.items()}
    owner_columns.update({pair: n_genes + index for index, pair in enumerate(pairs)})
    available = np.array([owner_columns.get(tuple(sorted(owner)), -1) for owner in owners], dtype=int)
    supported = available >= 0
    molecular = np.fromiter(map(bool, owners), bool)
    eligible = molecular if denominator == "molecular" else np.ones(len(owners), dtype=bool)
    n_variables = n_genes + len(pairs)

    energies = _target_energies(result)
    coefficients = np.zeros((len(target_names), n_variables))
    zero_targets = []
    for row, name in enumerate(target_names):
        if name not in energies:
            raise ValueError(f"Unknown panel target {name!r}. Choose from {', '.join(energies)}.")
        scale = energies[name][eligible].sum()
        if scale > 0:
            np.add.at(coefficients[row], available[supported], energies[name][supported] / scale)
        else:
            zero_targets.append(name)

    rows, columns, values = [], [], []
    for row, (left, right) in enumerate(pairs):
        i, j, edge = gene_columns[left], gene_columns[right], n_genes + row
        # x_i - y >= 0, x_j - y >= 0, y - x_i - x_j >= -1.
        rows.extend((3 * row, 3 * row, 3 * row + 1, 3 * row + 1, 3 * row + 2, 3 * row + 2, 3 * row + 2))
        columns.extend((i, edge, j, edge, edge, i, j))
        values.extend((1, -1, 1, -1, 1, -1, -1))
    edges = coo_matrix((values, (rows, columns)), shape=(3 * len(pairs), n_variables)).tocsr()
    edge_lower = np.tile([0.0, 0.0, -1.0], len(pairs))
    return _PanelProblem(candidates, coefficients, edges, edge_lower, tuple(zero_targets))


def _solve(
    problem: _PanelProblem,
    *,
    minimum: NDArray[np.float64] | None = None,
    budget: int | None = None,
    time_limit: float | None = None,
):
    if time_limit is not None and (not np.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("A time limit must be finite and positive.")
    n_genes = len(problem.candidates)
    n_variables = problem.coefficients.shape[1]
    indicator = np.r_[np.ones(n_genes), np.zeros(n_variables - n_genes)]
    if budget is None:
        matrix = vstack((problem.edges, problem.coefficients), format="csc")
        lower = np.r_[problem.edge_lower, minimum]
        upper = np.full(len(lower), np.inf)
        cost = indicator
        integrality = np.ones(n_variables, dtype=int)
    else:
        edges = hstack((problem.edges, csr_matrix((problem.edges.shape[0], 1))))
        targets = np.column_stack((problem.coefficients, -np.ones(problem.coefficients.shape[0])))
        cardinality = np.r_[indicator, 0.0]
        matrix = vstack((edges, targets, cardinality), format="csc")
        lower = np.r_[problem.edge_lower, np.zeros(len(targets)), -np.inf]
        upper = np.r_[np.full(len(lower) - 1, np.inf), budget]
        cost = np.r_[np.zeros(n_variables), -1.0]
        integrality = np.r_[np.ones(n_variables, dtype=int), 0]
    options = {"mip_rel_gap": 0.0}
    if time_limit is not None:
        options["time_limit"] = time_limit
    return milp(cost, integrality=integrality, bounds=Bounds(0.0, 1.0), constraints=LinearConstraint(matrix, lower, upper), options=options)


def _score(coverage: PanelCoverage, target: str, denominator: str) -> float:
    energy = coverage.targets[target]
    fraction = energy.molecular_fraction if denominator == "molecular" else energy.full_fraction
    return fraction if fraction is not None else 0.0


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None


def _postsolve(
    result: Decomposition,
    problem: _PanelProblem,
    solution,
    targets: Sequence[str],
    denominator: str,
    *,
    minimum: NDArray[np.float64] | None = None,
    budget: int | None = None,
) -> PanelSolution:
    bound = _finite(getattr(solution, "mip_dual_bound", None))
    gap = _finite(getattr(solution, "mip_gap", None))
    if budget is not None and bound is not None:
        bound = -bound
    if solution.x is None:
        status = "infeasible" if solution.status == 2 else "no_incumbent"
        return PanelSolution(status, None, None, bound, gap, str(solution.message))

    genes = tuple(gene for gene, value in zip(problem.candidates, solution.x) if value > 0.5)
    coverage = evaluate_panel(result, genes)
    fractions = np.array([_score(coverage, target, denominator) for target in targets])
    if minimum is not None and np.any(fractions + 1e-7 < minimum):
        return PanelSolution("no_incumbent", None, None, bound, gap, "Rounded incumbent failed a coverage constraint.")
    if budget is not None and len(genes) > budget:
        return PanelSolution("no_incumbent", None, None, bound, gap, "Rounded incumbent exceeded the panel budget.")
    objective = float(len(genes)) if budget is None else float(fractions.min())
    status = "optimal" if solution.status == 0 else "feasible"
    return PanelSolution(status, coverage, objective, bound, gap, str(solution.message))


def solve_panel(
    result: Decomposition,
    targets: Mapping[str, float],
    *,
    candidate_genes: Iterable[int] | None = None,
    denominator: str = "molecular",
    time_limit: float | None = None,
) -> PanelSolution:
    """Minimize size subject to all requested fixed-coordinate coverage fractions.

    Target keys are ``overall``, source names, and ``family:<name>``. A reported
    optimum is conditional on the candidate universe, the data and solver
    tolerances. A time-limited feasible panel includes its objective and bound.
    """
    if not targets:
        raise ValueError("Specify at least one panel target.")
    values = np.array(list(targets.values()), dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Panel coverage thresholds must be in [0, 1].")
    names = tuple(targets)
    problem = _panel_problem(result, names, candidate_genes, denominator)
    undefined = tuple(name for name in problem.zero_targets if targets[name] > 0)
    if undefined:
        return PanelSolution("not_estimable", None, None, None, None, f"Zero target energy for {', '.join(undefined)}.")
    if np.any(values > problem.coefficients.sum(axis=1) + 1e-12):
        return PanelSolution("infeasible", None, None, None, None, "Candidate gene coverage falls below a threshold.")
    if not np.any(values):
        return PanelSolution("optimal", evaluate_panel(result, ()), 0.0, 0.0, 0.0, "All target thresholds are zero.")
    fitted = _solve(problem, minimum=values, time_limit=time_limit)
    return _postsolve(result, problem, fitted, names, denominator, minimum=values)


def panel_frontier(
    result: Decomposition,
    sizes: Iterable[int],
    *,
    targets: Sequence[str] = ("overall",),
    candidate_genes: Iterable[int] | None = None,
    denominator: str = "molecular",
    time_limit: float | None = None,
) -> dict[int, PanelSolution]:
    """At each size budget, maximize the worst coverage across the target set."""
    budgets = _gene_set(sizes)
    if not budgets or not targets:
        raise ValueError("Specify at least one size budget and one panel target.")
    problem = _panel_problem(result, targets, candidate_genes, denominator)
    if problem.zero_targets:
        status = PanelSolution("not_estimable", None, None, None, None, f"Zero target energy for {', '.join(problem.zero_targets)}.")
        return dict.fromkeys(budgets, status)
    frontier = {}
    for size in budgets:
        fitted = _solve(problem, budget=size, time_limit=time_limit)
        frontier[size] = _postsolve(result, problem, fitted, targets, denominator, budget=size)
    return frontier


def panel_stability(
    results: Iterable[Decomposition],
    targets: Mapping[str, float],
    *,
    candidate_genes: Iterable[int] | None = None,
    denominator: str = "molecular",
    time_limit: float | None = None,
) -> PanelStability:
    """Summarize selection over independently refitted replicate-resample results.

    Frequencies and Jaccard similarity use feasible panels. Every attempt,
    including unsupported targets, is recorded in the status counts.
    """
    candidates = None if candidate_genes is None else _gene_set(candidate_genes)
    statuses: Counter[str] = Counter()
    panels = []
    coverage_fractions = {target: [] for target in targets}
    known_genes = set(candidates or ())
    metric_owners = None
    for result in results:
        if metric_owners is None:
            metric_owners = result.metric.owners
        if result.metric.owners != metric_owners:
            raise ValueError("Stability results must use the same registered molecular coordinates.")
        if candidates is None:
            known_genes.update(gene for owner in result.metric.owners for gene in owner)
        fitted = solve_panel(result, targets, candidate_genes=candidates, denominator=denominator, time_limit=time_limit)
        statuses[fitted.status] += 1
        if fitted.genes is not None:
            panels.append(set(fitted.genes))
            for target in targets:
                energy = fitted.coverage.targets[target]
                fraction = energy.molecular_fraction if denominator == "molecular" else energy.full_fraction
                coverage_fractions[target].append(fraction)
    counts = Counter(gene for panel in panels for gene in panel)
    frequency = {gene: counts[gene] / len(panels) for gene in sorted(known_genes)} if panels else {}
    jaccard = [len(i & j) / len(i | j) if i or j else 1.0 for i, j in combinations(panels, 2)]
    return PanelStability(
        frequency, float(np.mean(jaccard)) if jaccard else None, sum(statuses.values()),
        len(panels), statuses["optimal"], dict(statuses),
        {target: tuple(values) for target, values in coverage_fractions.items()},
    )


@dataclass(frozen=True)
class ReporterReconstruction:
    """Held-out paired errors and predictions for independent reporter coordinates."""

    validation_ids: tuple[Hashable, ...]
    donor_ids: tuple[Hashable, ...]
    observed: NDArray[np.float64]
    baseline_prediction: NDArray[np.float64]
    panel_prediction: NDArray[np.float64]
    coordinate_weights: NDArray[np.float64]
    donor_baseline_error: NDArray[np.float64]
    donor_panel_error: NDArray[np.float64]
    mean_improvement_interval: tuple[float, float] | None
    paired_sign_pvalue: float

    @property
    def donor_improvement(self) -> NDArray[np.float64]:
        return self.donor_baseline_error - self.donor_panel_error

    @property
    def mean_improvement(self) -> float:
        return float(self.donor_improvement.mean())

    @property
    def relative_improvement(self) -> float | None:
        baseline = self.donor_baseline_error.mean()
        return self.mean_improvement / float(baseline) if baseline > 0 else None


@dataclass(frozen=True)
class ReporterContrast:
    """Agreement for the same prespecified donor contrast of reporter outcomes."""

    observed: NDArray[np.float64]
    baseline: NDArray[np.float64]
    reconstructed: NDArray[np.float64]
    observed_energy: float
    baseline_error: float
    reconstruction_error: float

    @property
    def fidelity(self) -> float | None:
        return 1.0 - self.reconstruction_error / self.observed_energy if self.observed_energy else None

    @property
    def incremental_fidelity(self) -> float | None:
        improvement = self.baseline_error - self.reconstruction_error
        return improvement / self.observed_energy if self.observed_energy else None


def _matrix(value: ArrayLike, name: str, *, allow_empty_columns: bool = False) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim != 2 or not matrix.shape[0] or (not allow_empty_columns and not matrix.shape[1]):
        raise ValueError(f"{name} must be a two-dimensional matrix with observations and required columns.")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain finite values.")
    return matrix


def _ids(values: Sequence[Hashable], length: int, name: str, *, unique: bool) -> tuple[Hashable, ...]:
    identifiers = tuple(values)
    if len(identifiers) != length or any(value is None or value != value for value in identifiers):
        raise ValueError(f"{name} must contain one nonmissing identifier per row.")
    try:
        n_unique = len(set(identifiers))
    except TypeError as error:
        raise ValueError(f"{name} must contain hashable identifiers.") from error
    if unique and n_unique != length:
        raise ValueError(f"{name} must contain unique identifiers.")
    return identifiers


def _fit_reporters(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    design: NDArray[np.float64],
    validation_x: NDArray[np.float64],
    validation_design: NDArray[np.float64],
    groups: tuple[Hashable, ...],
    alpha: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    counts = Counter(groups)
    weights = np.array([1 / (len(counts) * counts[group]) for group in groups])
    sqrt_weights = np.sqrt(weights)[:, None]
    weighted_design = design * sqrt_weights
    inverse = np.linalg.pinv(weighted_design)
    projected = validation_design @ (inverse @ weighted_design)
    if not np.allclose(projected, validation_design, rtol=1e-7, atol=1e-9):
        raise ValueError("The validation design contains covariate levels unsupported in discovery.")
    coef_x = inverse @ (x * sqrt_weights)
    coef_y = inverse @ (y * sqrt_weights)
    baseline = validation_design @ coef_y

    residual_x = x - design @ coef_x
    residual_y = y - design @ coef_y
    scale = np.linalg.norm(residual_x * sqrt_weights, axis=0)
    tolerance = np.finfo(float).eps * max(design.shape) * np.max(np.abs(x), axis=0)
    active = scale > tolerance
    if not np.any(active):
        return baseline, baseline.copy()
    discovery = residual_x[:, active] / scale[active]
    validation_residual = validation_x[:, active] - validation_design @ coef_x[:, active]
    validation = validation_residual / scale[active]
    u, singular, right = np.linalg.svd(discovery * sqrt_weights, full_matrices=False)
    shrinkage = (singular / (np.square(singular) + alpha))[:, None]
    coefficients = right.T @ (shrinkage * (u.T @ (residual_y * sqrt_weights)))
    return baseline, baseline + validation @ coefficients


def reconstruct_reporters(
    discovery_input: ArrayLike,
    discovery_targets: ArrayLike,
    validation_input: ArrayLike,
    validation_targets: ArrayLike,
    *,
    discovery_design: ArrayLike,
    validation_design: ArrayLike,
    discovery_ids: Sequence[Hashable],
    validation_ids: Sequence[Hashable],
    target_owners: Sequence[Sequence[int]],
    input_genes: Sequence[int] | None = None,
    input_owners: Sequence[Sequence[int]] | None = None,
    discovery_groups: Sequence[Hashable] | None = None,
    validation_groups: Sequence[Hashable] | None = None,
    coordinate_weights: ArrayLike | None = None,
    alpha: float = 0.1,
    n_resamples: int = 999,
    seed: int = 0,
) -> ReporterReconstruction:
    """Fit a residualized ridge decoder and test incremental held-out agreement.

    Rows are matched within each input/target pair. The caller derives input
    measurements and reporter outcomes from independent cell aliquots and
    constructs the same covariate design for both splits. Gene-owned reporters
    must be disjoint from input genes. Register one owner set per input column
    using ``input_owners`` or one distinct gene per column using ``input_genes``.
    For structural reporters, encode outcomes
    with independent labels or reserved anchor genes and avoid exposing those
    labels, stratum counts, or state-dependent missingness in the input.

    The design should include relevant group indicators and covariates. An
    intercept is added internally. Ridge coefficients and preprocessing use
    discovery rows only. Optional group IDs keep repeated samples in the same
    split and give each biological replicate equal weight. The one-sided exact
    sign test asks whether more held-out donors improve than deteriorate among
    donors with unequal errors. The percentile interval uses a donor bootstrap
    conditional on the fitted panel and decoder.
    """
    x = _matrix(discovery_input, "Discovery input")
    y = _matrix(discovery_targets, "Discovery targets")
    new_x = _matrix(validation_input, "Validation input")
    new_y = _matrix(validation_targets, "Validation targets")
    design = _matrix(discovery_design, "Discovery design", allow_empty_columns=True)
    new_design = _matrix(validation_design, "Validation design", allow_empty_columns=True)
    if len(x) != len(y) or len(x) != len(design) or len(new_x) != len(new_y) or len(new_x) != len(new_design):
        raise ValueError("Input, targets and design must have aligned rows in each split.")
    if x.shape[1] != new_x.shape[1] or y.shape[1] != new_y.shape[1] or design.shape[1] != new_design.shape[1]:
        raise ValueError("Discovery and validation must use the same columns.")
    if (input_genes is None) == (input_owners is None):
        raise ValueError("Specify either input genes or input coordinate ownership.")
    if input_owners is not None:
        if len(input_owners) != x.shape[1] or any(not owner for owner in input_owners):
            raise ValueError("Specify nonempty gene ownership for each input column.")
        panel_genes = _gene_set(gene for owner in input_owners for gene in owner)
    else:
        panel_genes = _gene_set(input_genes)
        if len(input_genes) != x.shape[1] or len(panel_genes) != x.shape[1]:
            raise ValueError("Specify one distinct gene per input column.")
    if len(target_owners) != y.shape[1]:
        raise ValueError("Specify gene ownership for every target column, empty for a structural target.")
    target_genes = set(_gene_set(gene for owner in target_owners for gene in owner))
    if target_genes.intersection(panel_genes):
        raise ValueError("Input and reporter gene ownership must be disjoint.")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("The ridge penalty must be finite and positive.")
    if not isinstance(n_resamples, Integral) or isinstance(n_resamples, bool) or n_resamples < 0:
        raise ValueError("The number of bootstrap resamples must be a nonnegative integer.")

    ids = _ids(discovery_ids, len(x), "Discovery IDs", unique=True)
    new_ids = _ids(validation_ids, len(new_x), "Validation IDs", unique=True)
    if set(ids).intersection(new_ids):
        raise ValueError("Discovery and validation sample IDs overlap.")
    if (discovery_groups is None) != (validation_groups is None):
        raise ValueError("Provide biological replicate groups for both splits or neither.")
    groups = ids if discovery_groups is None else _ids(discovery_groups, len(x), "Discovery groups", unique=False)
    new_groups = new_ids if validation_groups is None else _ids(validation_groups, len(new_x), "Validation groups", unique=False)
    if set(groups).intersection(new_groups):
        raise ValueError("Discovery and validation biological replicates overlap.")

    weights = np.ones(y.shape[1]) if coordinate_weights is None else np.asarray(coordinate_weights, dtype=float)
    if weights.shape != (y.shape[1],) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Coordinate weights must be finite and nonnegative with positive total mass.")
    weights = weights / weights.sum()
    design = np.column_stack((np.ones(len(x)), design))
    new_design = np.column_stack((np.ones(len(new_x)), new_design))
    baseline, predicted = _fit_reporters(x, y, design, new_x, new_design, groups, alpha)

    donors = tuple(dict.fromkeys(new_groups))
    donor_index = {group: index for index, group in enumerate(donors)}
    row_groups = np.array([donor_index[group] for group in new_groups])
    counts = np.bincount(row_groups)
    loss_baseline = np.square(new_y - baseline) @ weights
    loss_panel = np.square(new_y - predicted) @ weights
    loss_baseline = np.bincount(row_groups, weights=loss_baseline) / counts
    loss_panel = np.bincount(row_groups, weights=loss_panel) / counts
    improvement = loss_baseline - loss_panel
    ties = np.isclose(loss_baseline, loss_panel, rtol=1e-12, atol=0.0)
    informative = int(np.count_nonzero(~ties))
    wins = int(np.count_nonzero((improvement > 0) & ~ties))
    pvalue = float(binomtest(wins, informative, p=0.5, alternative="greater").pvalue) if informative else 1.0
    interval = None
    if n_resamples and len(donors) > 1:
        generator = np.random.default_rng(seed)
        resampled = generator.integers(len(donors), size=(n_resamples, len(donors)))
        lower, upper = np.quantile(improvement[resampled].mean(axis=1), [0.025, 0.975])
        interval = (float(lower), float(upper))
    return ReporterReconstruction(new_ids, donors, new_y, baseline, predicted, weights, loss_baseline, loss_panel, interval, pvalue)


def evaluate_reporter_contrast(
    reconstruction: ReporterReconstruction, contrast_weights: ArrayLike
) -> ReporterContrast:
    """Apply the same design-derived contrast to observed and predicted outcomes.

    Contrast weights are aligned to ``validation_ids`` and supplied by the
    study design, for example for an adjusted species-by-condition interaction.
    This calculation covers the registered reporter coordinates.
    """
    weights = np.asarray(contrast_weights, dtype=float)
    if weights.shape != (len(reconstruction.validation_ids),) or not np.isfinite(weights).all():
        raise ValueError("Provide one finite contrast weight per validation row.")
    observed = weights @ reconstruction.observed
    baseline = weights @ reconstruction.baseline_prediction
    predicted = weights @ reconstruction.panel_prediction
    metric = reconstruction.coordinate_weights
    return ReporterContrast(
        observed,
        baseline,
        predicted,
        float(np.square(observed) @ metric),
        float(np.square(observed - baseline) @ metric),
        float(np.square(observed - predicted) @ metric),
    )
