"""Independent analyses of donor profiles, retained cells, and fitted discordance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import chain
from numbers import Integral

import numpy as np
import pandas as pd
from scipy import sparse

from .core import Decomposition
from .panels import PanelCoverage, direct_attribution, evaluate_panel, panel_frontier, panel_stability, solve_panel
from .reporters import ReporterEvaluation, evaluate_reporter_panel
from .summaries import DonorSummaries
from .viz_data import (
    OVERALL, _collector, _composition_rows, _panel_pareto_rows, _vector_tables,
    embedding_table,
)


def _label(comparison, default):
    value = default if comparison is None else comparison
    if not isinstance(value, str) or not value.strip():
        raise ValueError("comparison must be a nonempty label")
    return value


def summarize_cell_type_composition(profiles, schema=None, *, comparison=None):
    """Return captured cell-type fractions per donor/condition and their group means.

    Accept donor-state profiles from summarize_donor_state_profiles() or a
    DonorSummaries and its Schema. Each biological unit carries equal weight
    within its species and condition, regardless of how many cells were captured.
    """
    if isinstance(profiles, DonorSummaries):
        if schema is None:
            raise ValueError("Supply the state schema for low-level DonorSummaries")
        summaries = profiles
        species = tuple(summaries.obs.species.unique())
        default_label = " vs ".join(map(str, species))
    else:
        summaries, schema = profiles.summaries, profiles.schema
        species = profiles.species
        default_label = profiles.comparison
    if summaries.counts.shape != (len(summaries.obs), schema.n_states):
        raise ValueError("Counts must have one row per donor/condition and one column per registered state")
    if np.any(summaries.counts.sum(axis=1) <= 0):
        raise ValueError("Each donor/condition needs a positive captured cell count")
    tables, put = _collector(_label(comparison, default_label))
    _composition_rows(summaries, schema, put, include_states=False)
    frame = pd.DataFrame.from_records(tables["composition"])
    frame.attrs["label_orders"] = {
        "species": list(species), "condition": ["Control", "Disease"], "cell_type": list(schema.types),
    }
    return frame


def compute_cell_state_embedding(assigned, features=None, *, comparison=None, seed=42, cap=35,
                                 discovery=None, shown=None):
    """Fit donor-balanced control PCA, project retained cells, and return display coordinates.

    With an AssignedCellStates object, use the normalized anchors when at least
    two were reserved, otherwise the normalized molecular genes. The discovery
    split, when present, trains the axes on discovery controls and displays the
    estimation cells. An explicit feature matrix must follow retained cell order.
    Alternatively pass cell metadata and an aligned feature matrix.
    cap limits displayed cells per donor, condition, cell type and state.
    Set cap=None to return all eligible cells. The retained_cell_row index maps
    each coordinate back to its row in the pooled retained cell metadata.
    """
    if cap is not None and (not isinstance(cap, Integral) or isinstance(cap, bool) or cap < 1):
        raise ValueError("cap must be a positive integer or None")
    statuses = None
    if isinstance(assigned, pd.DataFrame):
        obs = assigned
        required = {"donor_id", "condition", "species", "state", "cell_type"}
        if missing := required.difference(obs):
            raise ValueError(f"Cell metadata lacks required embedding columns {sorted(missing)}")
        if obs.species.nunique() != 2 or obs[list(required)].isna().any().any():
            raise ValueError("Embedding requires two species and complete per-cell labels")
        if not obs.condition.isin([0, 1]).all():
            raise ValueError("Encode control as 0 and disease as 1 in the cell metadata")
        if features is None:
            raise ValueError("Supply aligned features with cell metadata")
        species = tuple(obs.species.unique())
        cell_types = tuple(obs.cell_type.unique())
        default_label = " vs ".join(map(str, species))
    else:
        prepared = assigned.prepared
        obs = pd.concat(assigned.cell_obs)
        default_label = prepared.comparison
        species, cell_types = prepared.species, assigned.schema.types
        if features is None:
            anchors = prepared.anchor_features
            if all(block is not None and block.shape[1] >= 2 for block in anchors):
                features = np.concatenate(anchors)
            else:
                features = assigned.normalized_molecular_features()
        if prepared.discovery_masks is not None:
            if discovery is not None:
                raise ValueError("The assigned cells already have a registered discovery split")
            discovery = np.concatenate(prepared.discovery_masks)
        if assigned.state_dictionary is not None:
            statuses = assigned.state_dictionary.status_by_label
    if isinstance(features, pd.DataFrame) and not obs.index.equals(features.index):
        raise ValueError("Feature rows must align with the supplied cell metadata")
    if sparse.issparse(features):
        features = features.toarray()
    if np.ndim(features) != 2:
        raise ValueError("Supply a two-dimensional matrix of retained cell features")
    for name, mask in (("discovery", discovery), ("shown", shown)):
        if mask is not None and (np.shape(mask) != (len(obs),) or np.asarray(mask).dtype != bool):
            raise ValueError(f"{name} must be a boolean mask aligned to the retained cells")
    if discovery is not None and shown is None:
        shown = ~np.asarray(discovery)
    rows = embedding_table(
        obs, features, _label(comparison, default_label), statuses=statuses,
        discovery=discovery, shown=shown, seed=seed, cap=len(obs) if cap is None else cap,
        include_row_index=True,
    )
    columns = ["retained_cell_row", "comparison", "species", "condition", "donor", "cell_type",
               "state", "x", "y", "status"]
    frame = pd.DataFrame.from_records(rows, columns=columns).set_index("retained_cell_row")
    frame.attrs["label_orders"] = {
        "species": list(species), "condition": ["Control", "Disease"], "cell_type": list(cell_types),
    }
    return frame


def _point(value):
    point = value if isinstance(value, Decomposition) else getattr(value, "decomposition", None)
    if not isinstance(point, Decomposition):
        raise TypeError("Supply the result of decompose_response_discordance() or a Decomposition")
    return point


def _indices(schema, genes):
    """Resolve public ortholog IDs or zero-based metric indices in supplied order."""
    by_name = {name: i for i, name in enumerate(schema.genes)}
    if isinstance(genes, str):
        genes = (genes,)
    indices = []
    for gene in genes:
        if isinstance(gene, str) and gene in by_name:
            indices.append(by_name[gene])
        elif isinstance(gene, Integral) and not isinstance(gene, bool) and 0 <= gene < len(by_name):
            indices.append(int(gene))
        else:
            raise ValueError(f"Unknown molecular gene {gene!r} in the registered schema")
    return tuple(indices)


@dataclass(frozen=True)
class GeneAttribution:
    """Gene-owned energy and signed source contributions with state-level plot tables."""

    gene_energy: dict[str, float]
    gene_source_energy: dict[str, dict[str, float]]
    decomposition: Decomposition
    comparison: str
    panel_genes: tuple[str, ...]

    @cached_property
    def plot_tables(self):
        tables, put = _collector(self.comparison)
        _vector_tables(self.decomposition, put, panels=set(self.panel_genes),
                       include={"attribution", "gene_free", "network"})
        return {name: tables[name] for name in ("attribution", "gene_free", "network")}


def attribute_discordance_to_genes(decomposition, *, comparison=None, panel_genes=()):
    """Allocate molecular coordinates to orthologs, splitting each edge equally.

    gene_energy includes only molecular coordinates. The separate gene_free
    plot table retains contributions from structural coordinates. panel_genes
    annotates selected genes and network endpoints for the figures.
    """
    point = _point(decomposition)
    schema = point.metric.schema
    panels = tuple(schema.genes[i] for i in _indices(schema, panel_genes))
    default_label = getattr(decomposition, "comparison", None) or "Cross-species comparison"
    weight = getattr(decomposition, "weight", 0.5)
    if weight != 0.5:
        default_label = f"{default_label} (reference weight {weight:g})"
    direct = direct_attribution(point, range(len(schema.genes)))
    energy = {schema.genes[i]: value for i, value in direct.gene_energy.items()}
    sources = {source: {schema.genes[i]: value for i, value in values.items()}
               for source, values in direct.gene_source_energy.items()}
    return GeneAttribution(energy, sources, point, _label(comparison, default_label), panels)


def _named_coverage(schema, coverage):
    return replace(coverage, genes=tuple(schema.genes[i] for i in coverage.genes))


def _named_solution(schema, solution):
    if solution.coverage is None:
        return solution
    return replace(solution, coverage=_named_coverage(schema, solution.coverage))


def evaluate_gene_panel_coverage(decomposition, genes):
    """Measure the specified panel's retained energies, coverage fractions, and signed contributions."""
    point = _point(decomposition)
    schema = point.metric.schema
    return _named_coverage(schema, evaluate_panel(point, _indices(schema, genes)))


def select_minimum_gene_panel(decomposition, targets, *, candidate_genes=None, denominator="molecular",
                              time_limit=None):
    """Find the smallest panel meeting every declared coverage target in the frozen metric."""
    point = _point(decomposition)
    schema = point.metric.schema
    candidates = None if candidate_genes is None else _indices(schema, candidate_genes)
    solution = solve_panel(point, targets, candidate_genes=candidates, denominator=denominator,
                           time_limit=time_limit)
    return _named_solution(schema, solution)


def compute_gene_panel_frontier(decomposition, sizes, *, targets=("overall",), candidate_genes=None,
                                denominator="molecular", time_limit=None):
    """Return the best worst-target coverage and selected gene IDs for each size budget."""
    point = _point(decomposition)
    schema = point.metric.schema
    candidates = None if candidate_genes is None else _indices(schema, candidate_genes)
    if isinstance(targets, str):
        targets = (targets,)
    frontier = panel_frontier(point, sizes, targets=targets, candidate_genes=candidates,
                              denominator=denominator, time_limit=time_limit)
    return {size: _named_solution(schema, solution) for size, solution in frontier.items()}


def assess_gene_panel_stability(decompositions, targets, *, candidate_genes=None, denominator="molecular",
                                time_limit=None):
    """Compare selections and target coverage fractions across supplied resampled decompositions."""
    points = map(_point, decompositions)
    first = next(points, None)
    if first is None:
        raise ValueError("Supply at least one resampled decomposition")
    schema = first.metric.schema
    candidates = None if candidate_genes is None else _indices(schema, candidate_genes)

    def aligned_points():
        for point in chain((first,), points):
            if point.metric.schema != schema or point.metric.families != first.metric.families:
                raise ValueError("Resampled decompositions must use the same ordered gene and state coordinates")
            yield point

    result = panel_stability(aligned_points(), targets, candidate_genes=candidates,
                             denominator=denominator, time_limit=time_limit)
    return replace(result, selection_frequency={
        schema.genes[i]: value for i, value in result.selection_frequency.items()
    })


@dataclass(frozen=True)
class HeldoutReporterReconstruction:
    """Independent reporter results indexed by panel label, with coordinates for plotting."""

    evaluations: dict[str, ReporterEvaluation]
    plot_tables: dict[str, list[dict]]


def evaluate_heldout_reporter_reconstruction(discovery, validation, schema, panel, reporter_modules, *,
                                             direct_coverage=None, comparison=None, covariates=(),
                                             study="study", min_donors=3, n_resamples=0, seed=123,
                                             alpha=.1, reference_weight=.5):
    """Evaluate one panel, or a mapping of panel labels to genes, on independent aliquots.

    discovery and validation each contain (input, reporter) DonorSummaries on
    disjoint biological units. reporter_modules names prespecified complete
    modules. Supply the corresponding held-out evaluate_gene_panel_coverage()
    result(s) under direct_coverage to also produce the coverage/reconstruction
    Pareto table. For multiple panels, key coverage by the same panel labels.
    """
    for split in (discovery, validation):
        if (not isinstance(split, (tuple, list)) or len(split) != 2
                or not all(isinstance(part, DonorSummaries) for part in split)):
            raise ValueError("Each split must contain two independent aliquots as DonorSummaries")
        if split[0] is split[1]:
            raise ValueError("Input and reporter measurements must come from independent aliquots")
    comparison = _label(comparison, " vs ".join(map(str, discovery[0].obs.species.unique())))
    panels = panel if isinstance(panel, Mapping) else {"Selected panel": panel}
    if not panels:
        raise ValueError("Supply at least one gene panel")
    if isinstance(direct_coverage, PanelCoverage) and len(panels) == 1:
        direct_coverage = {next(iter(panels)): direct_coverage}
    if direct_coverage is not None and (
        not isinstance(direct_coverage, Mapping) or set(direct_coverage) != set(panels)
    ):
        raise ValueError("Supply one direct coverage result per panel with matching labels")
    modules = tuple(_indices(schema, module) for module in reporter_modules)
    evaluations, eligible = {}, []
    tables, put = _collector(comparison)
    for label, genes in panels.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Panel labels must be nonempty strings")
        indices = _indices(schema, genes)
        coverage = direct_coverage[label] if direct_coverage is not None else None
        if direct_coverage is not None and (
            not isinstance(coverage, PanelCoverage) or set(_indices(schema, coverage.genes)) != set(indices)
        ):
            raise ValueError(f"Direct coverage for {label!r} must describe the same selected genes")
        measured = evaluate_reporter_panel(
            discovery, validation, schema, indices, modules, covariates=covariates,
            study=study, min_donors=min_donors, n_resamples=n_resamples, seed=seed, alpha=alpha,
            reference_weight=reference_weight, capture_coordinates=True,
        )
        evaluations[label] = measured
        for row in measured.coordinates:
            put("reconstruction", panel=label, **row)
        gain = measured.scores[OVERALL]["relative_improvement"]
        if coverage is not None and coverage.overall.molecular_fraction is not None and gain is not None:
            low, high = measured.bootstrap_intervals[OVERALL] or (None, None)
            eligible.append(dict(panel=label, kind=label, size=len(set(indices)),
                                 coverage=coverage.overall.molecular_fraction, improvement=gain,
                                 lower=low, upper=high, phase="Held-out"))
    for row in _panel_pareto_rows(eligible):
        put("panel_pareto", **row)
    return HeldoutReporterReconstruction(evaluations, dict(tables))
