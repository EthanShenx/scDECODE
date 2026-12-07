"""Panel optimization used by the historical simulation and IPF research benchmarks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Generic

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

from scdecode.core import Decomposition
from scdecode.panels import Gene, PanelCoverage, _gene_set, _target_energies, evaluate_panel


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
