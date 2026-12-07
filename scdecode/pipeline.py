"""Public AnnData input and held-out state dictionary workflows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property
from inspect import signature
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from .atlas import AtlasAudit, align_atlas_counts, audit_cohorts
from .core import Schema
from .estimate import Fit, fit
from .states import StateDictionary, fit_state_dictionary
from .summaries import DonorSummaries, _normalise, select_orthologs, summarize


UNRESOLVED_TYPE = "__unresolved_type__"
UNRESOLVED_STATE = "__unresolved__"


@dataclass(frozen=True)
class AnnDataResult:
    """Fitted analysis, with enough metadata to audit the input and split."""

    fit: Fit
    summaries: DonorSummaries
    state_dictionary: StateDictionary | None
    discovery_fit: Fit | None
    qc: pd.DataFrame
    cell_obs: tuple[pd.DataFrame, pd.DataFrame]


@dataclass(frozen=True)
class AtlasInputs:
    datasets: Mapping[str, AnnData]
    audit: AtlasAudit


def _unique_roles(roles: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    if any(isinstance(role, str) for role in roles):
        raise ValueError("Each gene role must be a sequence of ortholog IDs")
    identifiers = tuple(tuple(role) for role in roles)
    combined = [name for role in identifiers for name in role]
    if any(not isinstance(name, str) or not name.strip() for name in combined):
        raise ValueError("Use nonblank ortholog ID strings for gene roles")
    if len(combined) != len(set(combined)):
        raise ValueError("Molecular, normalization, and anchor roles must be disjoint and unique")
    return identifiers


def _ortholog_columns(orthologs, names, roles, species):
    fields = ["ortholog_id", *species]
    if any(field not in orthologs for field in fields):
        raise ValueError(f"The ortholog registry requires columns {fields}")
    registry = orthologs.loc[:, fields].copy()
    if (
        registry.isna().any().any() or
        any(not registry[field].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
            for field in fields) or
        any(not registry[field].is_unique for field in fields)
    ):
        raise ValueError("The ortholog registry requires complete, unique one-to-one IDs")
    registry = registry.set_index("ortholog_id", drop=False)
    selected = tuple(gene for role in roles for gene in role)
    unknown = pd.Index(selected).difference(registry.index)
    if len(unknown):
        raise ValueError(f"{len(unknown)} role genes are absent from the ortholog registry")
    selected_map = registry.loc[list(selected)]
    stops = np.cumsum([len(role) for role in roles])[:-1]
    return tuple(
        tuple(np.split(select_orthologs(variables, selected_map, species=label), stops))
        for variables, label in zip(names, species, strict=True)
    )


def _subtype_column(adata, state_column):
    if state_column == "state" and "state" not in adata.obs and "subtype" in adata.obs:
        return "subtype"
    return state_column


def _analysis_obs(adata, species, covariates, state_column, learn_states):
    required = ["donor_id", "condition", "cell_type", *covariates]
    if not learn_states:
        state_column = _subtype_column(adata, state_column)
        if state_column in required:
            raise ValueError("The subtype column must be distinct from the other analysis labels and covariates")
        required.append(state_column)
    absent = set(required).difference(adata.obs.columns)
    if absent:
        raise ValueError(f"{species} AnnData is missing obs columns {sorted(absent)}")
    obs = adata.obs.loc[:, required].copy()
    if "species" in adata.obs and not adata.obs["species"].eq(species).all():
        raise ValueError(f"AnnData species values disagree with the input label {species}")
    donor = obs["donor_id"].astype("string").str.strip()
    if donor.isna().any() or donor.eq("").any():
        raise ValueError(f"{species} input requires nonblank donor IDs")
    if obs["condition"].isna().any() or not obs["condition"].isin([0, 1]).all():
        raise ValueError(f"{species} input requires condition 0 (control) or 1 (disease)")
    obs["donor_id"] = donor.astype(str)
    obs["condition"] = obs["condition"].astype(int)
    cell_type = obs["cell_type"].astype("string").str.strip()
    obs["cell_type"] = cell_type.replace("", UNRESOLVED_TYPE).fillna(UNRESOLVED_TYPE).astype(str)
    if not learn_states:
        state = obs.pop(state_column).astype("string").str.strip()
        obs["state"] = state.replace("", UNRESOLVED_STATE).fillna(UNRESOLVED_STATE).astype(str)
    obs["species"] = species
    return obs


def _matrix(adata, layer):
    if layer is not None and layer not in adata.layers:
        raise ValueError(f"AnnData has no count layer {layer!r}")
    matrix = adata.X if layer is None else adata.layers[layer]
    if matrix is None:
        raise ValueError("AnnData requires a count matrix")
    return matrix.tocsr() if sparse.issparse(matrix) else matrix


def _positive_depth_rows(matrix, normalizer, chunk_size):
    keep = np.zeros(matrix.shape[0], dtype=bool)
    for start in range(0, matrix.shape[0], chunk_size):
        end = min(start + chunk_size, matrix.shape[0])
        chunk = matrix[start:end]
        background = chunk[:, normalizer]
        finite = background.data if sparse.issparse(background) else background
        if not np.isfinite(finite).all() or np.any(finite < 0):
            raise ValueError("Normalization counts must be nonnegative and finite")
        totals = np.asarray(background.sum(axis=1)).ravel()
        usable = np.isfinite(totals) & (totals > 0)
        keep[start:end] = usable
    return keep


@dataclass(frozen=True)
class _Rows:
    """Read selected count rows without copying a complete backed matrix."""

    matrix: object
    selected: np.ndarray

    @property
    def shape(self):
        return (len(self.selected), self.matrix.shape[1])

    def __getitem__(self, rows):
        return self.matrix[self.selected[rows], :]


def _discovery_masks(obs, discovery_units):
    if discovery_units is None:
        return None
    labels = set()
    for unit in discovery_units:
        if isinstance(unit, str) or len(unit) != 2:
            raise ValueError("Provide discovery units as (species, donor_id) pairs")
        labels.add(tuple(map(str, unit)))
    units = [list(zip(cells.species, cells.donor_id)) for cells in obs]
    if not labels or labels - {unit for block in units for unit in block}:
        raise ValueError("Discovery units must exist after count QC")
    masks = tuple(np.array([unit in labels for unit in block]) for block in units)
    if any(not mask.any() or mask.all() for mask in masks):
        raise ValueError("Each species needs both discovery and held-out biological units")
    return masks


def _fixed_levels(obs, discovery, state_levels):
    if state_levels is None:
        discovery_obs = pd.concat(
            obs if discovery is None else [block.loc[mask] for block, mask in zip(obs, discovery)]
        )
        state_levels = discovery_obs.groupby("cell_type", sort=True).state.unique().to_dict()
    if not state_levels or isinstance(state_levels, str):
        raise ValueError("Fixed state levels require a mapping of types to state labels")
    levels = {}
    for cell_type, labels in state_levels.items():
        if (
            not isinstance(cell_type, str) or not cell_type.strip() or isinstance(labels, str) or
            any(not isinstance(label, str) or not label.strip() for label in labels)
        ):
            raise ValueError("Use nonblank strings in the fixed state table")
        levels[cell_type] = tuple(dict.fromkeys((*labels, UNRESOLVED_STATE)))
    levels.setdefault(UNRESOLVED_TYPE, (UNRESOLVED_STATE,))
    for block in obs:
        block.loc[~block.cell_type.isin(levels), "cell_type"] = UNRESOLVED_TYPE
        known = [(kind, label) for kind, states in levels.items() for label in states]
        pair = pd.MultiIndex.from_frame(block[["cell_type", "state"]])
        block.loc[~pair.isin(known), "state"] = UNRESOLVED_STATE
    return levels


def _combine(summaries: Sequence[DonorSummaries]) -> DonorSummaries:
    return DonorSummaries(
        pd.concat([item.obs for item in summaries], ignore_index=True),
        *[np.concatenate([getattr(item, field) for item in summaries])
          for field in ("counts", "mean", "log_sd", "dependence")],
    )


@dataclass(frozen=True)
class _SpeciesCounts:
    matrix_or_path: object
    retained_rows: np.ndarray
    molecular_columns: np.ndarray
    normalization_columns: np.ndarray
    anchor_columns: np.ndarray
    layer: str | None

    @contextmanager
    def matrix(self):
        if isinstance(self.matrix_or_path, Path):
            from anndata import read_h5ad

            dataset = read_h5ad(self.matrix_or_path, backed="r")
            try:
                yield _matrix(dataset, self.layer)
            finally:
                dataset.file.close()
        else:
            yield self.matrix_or_path

    def normalized_features(self, columns, depth, chunk_size):
        values = np.empty((len(self.retained_rows), len(columns)))
        with self.matrix() as matrix:
            rows = _Rows(matrix, self.retained_rows)
            for start in range(0, len(self.retained_rows), chunk_size):
                block = slice(start, start + chunk_size)
                normalized = _normalise(rows[block], columns, self.normalization_columns, depth)
                values[block] = normalized.toarray() if sparse.issparse(normalized) else normalized
        return values


@dataclass(frozen=True, eq=False)
class CrossSpeciesInputs:
    """Aligned count sources, retained cell metadata, donor split and analysis settings.

    With a configuration path, files are opened only while a step reads counts.
    With caller-owned backed AnnData, keep its file open through the last count-reading step.
    """

    species: tuple[str, str]
    genes: tuple[str, ...]
    normalization_genes: tuple[str, ...]
    anchor_genes: tuple[str, ...]
    modules: tuple[tuple[int, ...], ...]
    cell_obs: tuple[pd.DataFrame, pd.DataFrame]
    counts: tuple[_SpeciesCounts, _SpeciesCounts]
    qc: pd.DataFrame
    discovery_masks: tuple[np.ndarray, np.ndarray] | None
    state_levels: Mapping | None
    state_options: dict
    study: str | None
    covariates: tuple[str, ...]
    min_donors: int
    normalization_depth: float
    summary_options: dict
    fit_options: dict
    comparison: str
    bootstrap_draws: int
    bootstrap_seed: int

    @cached_property
    def anchor_features(self):
        """Reserved-depth log1p anchor features for each species' retained cells."""
        if not self.anchor_genes:
            return (None, None)
        return tuple(block.normalized_features(
            block.anchor_columns, self.normalization_depth, self.summary_options.get("chunk_size", 4096)
        ) for block in self.counts)


@dataclass(frozen=True)
class CellStateDictionary(StateDictionary):
    """Learned state dictionary with its ordered anchor and normalization coordinates."""

    anchor_genes: tuple[str, ...]
    normalization_genes: tuple[str, ...]
    normalization_depth: float


@dataclass(frozen=True, eq=False)
class AssignedCellStates:
    """Assigned cell labels and the shared type/state coordinates for donor summaries."""

    prepared: CrossSpeciesInputs
    cell_obs: tuple[pd.DataFrame, pd.DataFrame]
    schema: Schema
    state_dictionary: StateDictionary | None

    def normalized_molecular_features(self):
        """Load retained, normalized molecular features, in cell_obs species and row order."""
        inputs = self.prepared
        return np.concatenate([block.normalized_features(
            block.molecular_columns, inputs.normalization_depth, inputs.summary_options.get("chunk_size", 4096)
        ) for block in inputs.counts])


@dataclass(frozen=True, eq=False)
class DonorStateProfiles:
    """Donor-level sufficient statistics and design metadata for a stepwise fit."""

    summaries: DonorSummaries
    discovery_summaries: DonorSummaries | None
    schema: Schema
    species: tuple[str, str]
    study: str | None
    covariates: tuple[str, ...]
    min_donors: int
    fit_options: dict
    comparison: str
    bootstrap_draws: int
    bootstrap_seed: int


def prepare_cross_species_inputs(first, second=None, orthologs=None, **analysis) -> CrossSpeciesInputs:
    """Align one-to-one orthologs and apply reserved-depth QC without fitting a model.

    Supply a fit configuration path, or two AnnData objects and an ortholog registry
    with the same analysis keywords as run_moment_anndata. Keyword options override the
    configuration's analysis settings. Retained counts can be streamed by later steps.
    """
    if isinstance(first, (Path, str)):
        from .cli import _fit_inputs, _load_fit_config

        if second is not None or orthologs is not None:
            raise ValueError("Pass either a configuration path or two AnnData objects and orthologs")
        config = _load_fit_config(Path(first))
        if config.method == "population":
            raise ValueError("Use run_population_anndata or scdecode fit for a population configuration")
        options = {**config.analysis, **analysis}
        with _fit_inputs(config) as (datasets, registry):
            return _prepare_cross_species_inputs(
                *datasets, registry, species=config.species, paths=tuple(config.datasets.values()),
                comparison=config.comparison, bootstrap_draws=config.bootstrap_draws,
                bootstrap_seed=config.bootstrap_seed, **options,
            )
    if second is None or orthologs is None:
        raise ValueError("Two AnnData objects and a one-to-one ortholog registry are required")
    return _prepare_cross_species_inputs(first, second, orthologs, **analysis)


def _prepare_cross_species_inputs(
    first, second, orthologs, *, molecular_genes, normalization_genes, species=("human", "mouse"),
    anchor_genes=(), modules=(), learn_states=False, discovery_units=None, state_levels=None,
    state_column="state", layer=None, covariates=(), study="study", min_donors=3,
    normalization_depth=1000.0, state_options=None, summary_options=None, fit_options=None,
    paths=None, comparison=None, bootstrap_draws=199, bootstrap_seed=42,
):
    fit_options = dict(fit_options or {})
    try:
        signature(fit).bind(None, None, species=species, covariates=covariates,
                            study=study, min_donors=min_donors, **fit_options)
    except TypeError as error:
        raise ValueError(f"Invalid fit_options: {error}") from error
    if len(species) != 2 or len(set(species)) != 2 or not all(
        isinstance(name, str) and bool(name.strip()) and name != "ortholog_id" for name in species
    ):
        raise ValueError("Provide two distinct species and matching ortholog column names")
    genes, normalization, anchors = _unique_roles((molecular_genes, normalization_genes, anchor_genes))
    if not genes or not normalization:
        raise ValueError("Molecular and reserved normalization gene roles must be nonempty")
    if not np.isfinite(normalization_depth) or normalization_depth <= 0:
        raise ValueError("The fixed normalization depth must be positive")
    if min_donors < 2:
        raise ValueError("At least two biological units per arm are required")
    fields = tuple(covariates) + ((study,) if study else ())
    if len(set(fields)) != len(fields) or set(fields) & {"donor_id", "condition", "species", "cell_type", state_column}:
        raise ValueError("Study and covariate columns must be distinct from analysis labels")
    module_indices = {gene: index for index, gene in enumerate(genes)}
    try:
        encoded_modules = tuple(tuple(module_indices[gene] for gene in module) for module in modules)
    except KeyError as error:
        raise ValueError("Dependence modules may only contain molecular genes") from error
    summary_options = dict(summary_options or {})
    chunk_size = summary_options.get("chunk_size", 4096)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    datasets = (first, second)
    columns = _ortholog_columns(orthologs, [adata.var_names for adata in datasets], (genes, normalization, anchors), species)
    tables, counts, qc = [], [], []
    for i, (adata, (gene_idx, norm_idx, anchor_idx), name) in enumerate(zip(datasets, columns, species, strict=True)):
        matrix = _matrix(adata, layer)
        # Users can choose the learned-state branch on inputs without fixed annotations.
        missing_state = _subtype_column(adata, state_column) not in adata.obs and bool(anchors)
        obs = _analysis_obs(adata, name, fields, state_column, learn_states or missing_state)
        keep = _positive_depth_rows(matrix, norm_idx, chunk_size)
        if not keep.any():
            raise ValueError(f"{name} has no cells with positive reserved normalization counts")
        qc.append(
            obs.assign(retained=keep).groupby(["species", "condition", "donor_id"])["retained"]
            .agg(input_cells="size", retained_cells="sum").reset_index()
        )
        tables.append(obs.loc[keep].copy())
        counts.append(_SpeciesCounts(matrix if paths is None else paths[i], np.flatnonzero(keep),
                                     gene_idx, norm_idx, anchor_idx, layer))
    qc_report = pd.concat(qc, ignore_index=True)
    qc_report["excluded_zero_depth"] = qc_report.input_cells - qc_report.retained_cells
    inputs = CrossSpeciesInputs(
        species=tuple(species), genes=genes, normalization_genes=normalization, anchor_genes=anchors,
        modules=encoded_modules, cell_obs=tuple(tables), counts=tuple(counts), qc=qc_report,
        discovery_masks=None, state_levels=state_levels, state_options=dict(state_options or {}),
        study=study, covariates=tuple(covariates), min_donors=min_donors, normalization_depth=normalization_depth,
        summary_options=summary_options, fit_options=fit_options,
        comparison=comparison or " vs ".join(species), bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
    )
    if discovery_units is None:
        return inputs
    return split_discovery_and_estimation_donors(inputs, discovery_units)


def split_discovery_and_estimation_donors(inputs: CrossSpeciesInputs, discovery_units=None) -> CrossSpeciesInputs:
    """Reserve whole (species, donor_id) units for learning and use the complement for estimation."""
    if discovery_units is None:
        if inputs.discovery_masks is None:
            raise ValueError("Supply discovery units as (species, donor_id) pairs")
        return inputs
    if {"frozen", "metric", "fixed_controls"} & set(inputs.fit_options):
        raise ValueError("A discovery split determines its frozen metric without overrides")
    return replace(inputs, discovery_masks=_discovery_masks(inputs.cell_obs, discovery_units))


def _assigned_states(inputs, tables, levels, dictionary=None):
    statuses = None if dictionary is None else dictionary.status_by_label
    eligible = tuple(
        kind != UNRESOLVED_TYPE and state != UNRESOLVED_STATE and
        (statuses is None or statuses[state] in {"healthy_matched", "novel_matched"})
        for kind, states in levels.items() for state in states
    )
    schema = Schema(tuple(levels), tuple(levels.values()), inputs.genes, inputs.modules, eligible)
    return AssignedCellStates(inputs, tables, schema, dictionary)


def use_annotated_cell_states(inputs: CrossSpeciesInputs, *, state_levels=None) -> AssignedCellStates:
    """Map input annotations to the declared levels or those observed among discovery donors."""
    if any("state" not in table for table in inputs.cell_obs):
        raise ValueError("Fixed states require annotated state labels in both species")
    tables = tuple(block.copy() for block in inputs.cell_obs)
    levels = _fixed_levels(tables, inputs.discovery_masks, inputs.state_levels if state_levels is None else state_levels)
    return _assigned_states(inputs, tables, levels)


def fit_cell_state_dictionary(inputs: CrossSpeciesInputs, **options) -> CellStateDictionary:
    """Learn state templates using only normalized anchors from the declared discovery donors."""
    masks = inputs.discovery_masks
    if masks is None or not inputs.anchor_genes:
        raise ValueError("Learning states requires anchors and discovery units")
    training = pd.concat([table.loc[mask] for table, mask in zip(inputs.cell_obs, masks, strict=True)])
    model = fit_state_dictionary(
        np.concatenate([data[mask] for data, mask in zip(inputs.anchor_features, masks, strict=True)]),
        species=training["species"], donor=training["donor_id"], condition=training["condition"],
        cell_type=training["cell_type"], **{**inputs.state_options, **options},
    )
    return CellStateDictionary(model.species_names, model.feature_count, model.labels_by_type, model.lineages,
                               inputs.anchor_genes, inputs.normalization_genes, inputs.normalization_depth)


def assign_cell_states(inputs: CrossSpeciesInputs, dictionary: StateDictionary) -> AssignedCellStates:
    """Apply a frozen dictionary to retained cells in its original anchor coordinates.

    Stepwise dictionaries carry the ordered gene IDs and normalization settings.
    With a legacy StateDictionary, supply the same ordered anchor genes and scaling
    used for its training.
    """
    if len(inputs.anchor_genes) != dictionary.feature_count:
        raise ValueError("Anchor feature width differs from the fitted dictionary")
    if isinstance(dictionary, CellStateDictionary) and (
        inputs.anchor_genes != dictionary.anchor_genes
        or set(inputs.normalization_genes) != set(dictionary.normalization_genes)
        or inputs.normalization_depth != dictionary.normalization_depth
    ):
        raise ValueError("Assignment must use the dictionary's anchor order and normalization settings")
    tables = tuple(block.copy() for block in inputs.cell_obs)
    levels = dict(dictionary.labels_by_type)
    levels[UNRESOLVED_TYPE] = (UNRESOLVED_STATE,)
    for block, data in zip(tables, inputs.anchor_features, strict=True):
        known = block.cell_type.isin(dictionary.labels_by_type) & block.cell_type.ne(UNRESOLVED_TYPE)
        block.loc[~known, "cell_type"] = UNRESOLVED_TYPE
        assignment = dictionary.transform(data, species=block.species, cell_type=block.cell_type)
        block["state"] = np.where(known, assignment.labels, UNRESOLVED_STATE)
    return _assigned_states(inputs, tables, levels, dictionary)


def summarize_donor_state_profiles(
    inputs: CrossSpeciesInputs, states: AssignedCellStates, **options,
) -> DonorStateProfiles:
    """Compute normalized moments, dependence and cell counts per donor, arm and state."""
    if states.prepared is not inputs:
        raise ValueError("Summarize cell states assigned to these prepared inputs and donor split")
    summary_options = {**inputs.summary_options, **options}
    fields = inputs.covariates + ((inputs.study,) if inputs.study else ())

    def summarize_selected(masks):
        blocks = []
        for source, table, mask in zip(inputs.counts, states.cell_obs, masks, strict=True):
            with source.matrix() as matrix:
                blocks.append(summarize(
                    _Rows(matrix, source.retained_rows[mask]), table.loc[mask], states.schema,
                    gene_columns=source.molecular_columns, normalization_columns=source.normalization_columns,
                    normalization_depth=inputs.normalization_depth, covariates=fields, **summary_options,
                ))
        return _combine(blocks)

    discovery = inputs.discovery_masks
    training = None
    if discovery is None:
        selection = tuple(np.ones(len(table), dtype=bool) for table in states.cell_obs)
    else:
        training = summarize_selected(discovery)
        selection = tuple(~mask for mask in discovery)
    return DonorStateProfiles(
        summarize_selected(selection), training, states.schema, inputs.species, inputs.study, inputs.covariates,
        inputs.min_donors, dict(inputs.fit_options), inputs.comparison, inputs.bootstrap_draws, inputs.bootstrap_seed,
    )


def run_anndata(first: AnnData, second: AnnData, orthologs: pd.DataFrame, *,
                method: str = "population", **analysis):
    """Fit the donor-standardized population comparison to two annotated count datasets.

    Population options are documented in run_population_anndata. Select
    method="moment" for the five-source analysis and its AnnDataResult.
    """
    if method == "population":
        from .population_inputs import run_population_anndata
        return run_population_anndata(first, second, orthologs, **analysis)
    if method == "moment":
        return run_moment_anndata(first, second, orthologs, **analysis)
    raise ValueError("Choose 'population' or 'moment' as the fit method")


def run_moment_anndata(
    first: AnnData,
    second: AnnData,
    orthologs: pd.DataFrame,
    *,
    species: tuple[str, str] = ("human", "mouse"),
    molecular_genes: Sequence[str],
    normalization_genes: Sequence[str],
    anchor_genes: Sequence[str] = (),
    modules: Sequence[Sequence[str]] = (),
    learn_states: bool = False,
    discovery_units: Iterable[tuple[str, str]] | None = None,
    state_levels: Mapping[str, Sequence[str]] | None = None,
    state_column: str = "state",
    layer: str | None = None,
    covariates: Sequence[str] = (),
    study: str | None = "study",
    min_donors: int = 3,
    normalization_depth: float = 1000.0,
    state_options: Mapping | None = None,
    summary_options: Mapping | None = None,
    fit_options: Mapping | None = None,
) -> AnnDataResult:
    """Normalize, summarize and fit two comparable annotated count datasets.

    Ordinal roles use a one-to-one ortholog registry. Analysis retains cells
    after positive reserved-depth QC, including unresolved states. Discovery is
    partitioned by (species, donor_id), so repeated specimens remain together.
    When supplied, discovery units train the metric and any learned dictionary.
    The remaining units estimate the frozen contrast.
    """
    inputs = prepare_cross_species_inputs(
        first, second, orthologs, species=species, molecular_genes=molecular_genes,
        normalization_genes=normalization_genes, anchor_genes=anchor_genes, modules=modules,
        learn_states=learn_states, discovery_units=discovery_units, state_levels=state_levels,
        state_column=state_column, layer=layer, covariates=covariates, study=study,
        min_donors=min_donors, normalization_depth=normalization_depth, state_options=state_options,
        summary_options=summary_options, fit_options=fit_options,
    )
    if learn_states:
        if state_levels is not None:
            raise ValueError("Learning states requires anchors, discovery units, and no fixed state table")
        states = assign_cell_states(inputs, fit_cell_state_dictionary(inputs))
    else:
        states = use_annotated_cell_states(inputs)
    donors = summarize_donor_state_profiles(inputs, states)
    common = dict(species=inputs.species, covariates=inputs.covariates, study=study, min_donors=min_donors)
    options = inputs.fit_options
    training_fit = None
    if donors.discovery_summaries is None:
        result = fit(donors.summaries, states.schema, **common, **options)
    else:
        training_fit = fit(donors.discovery_summaries, states.schema, **common, **options)
        validation_options = {key: value for key, value in options.items() if key != "metric_options"}
        result = fit(
            donors.summaries, training_fit.schema, metric=training_fit.metric, frozen=True,
            fixed_controls=training_fit.controls, **common, **validation_options,
        )
    model = states.state_dictionary
    if model is not None:
        model = StateDictionary(model.species_names, model.feature_count, model.labels_by_type, model.lineages)
    return AnnDataResult(result, donors.summaries, model, training_fit, inputs.qc, states.cell_obs)


def prepare_atlas_inputs(
    libraries: Mapping[str, AnnData],
    metadata: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    cell_type_map: pd.DataFrame,
    state_map: pd.DataFrame | None = None,
    min_donors_per_arm: int = 2,
) -> AtlasInputs:
    """Apply explicit common labels and align corrected libraries by species.

    The metadata carries original labels in cell_type and, if a state table is
    supplied, state. Mapping-table fields identify these as source_cell_type and
    source_state. Unmapped labels keep an explicit unresolved coordinate.
    """
    audit = audit_cohorts(metadata, manifest, min_donors_per_arm=min_donors_per_arm)
    if not audit.ready:
        raise ValueError("Atlas cohort audit failed. " + " ".join(audit.issues))
    type_columns = ["species", "source_cell_type", "cell_type"]
    mapping = cell_type_map.loc[:, type_columns].copy().astype("string")
    if mapping.isna().any().any() or mapping.duplicated(type_columns[:2]).any():
        raise ValueError("Each species-specific source type needs at most one canonical label")
    if state_map is not None:
        state_columns = ["species", "source_cell_type", "source_state", "state"]
        states = state_map.loc[:, state_columns].copy().astype("string")
        if states.isna().any().any() or states.duplicated(state_columns[:3]).any():
            raise ValueError("Each species, source type, and source state needs at most one canonical label")
        if "state" not in metadata:
            raise ValueError("Metadata must carry source state labels to apply a state map")
    datasets = {}
    for name, cohort in audit.included_manifest.groupby("species", sort=False):
        cells = metadata.rename(columns={"cell_type": "source_cell_type", "state": "source_state"})
        cells = cells.loc[cells["library_id"].astype(str).isin(cohort["library_id"])].copy()
        types = mapping.loc[mapping.species == name].set_index("source_cell_type")["cell_type"]
        cells["source_cell_type"] = cells["source_cell_type"].astype("string")
        cells["cell_type"] = cells["source_cell_type"].map(types).fillna(UNRESOLVED_TYPE)
        if state_map is not None:
            state_labels = states.loc[states.species == name].drop(columns="species")
            cells["source_state"] = cells["source_state"].astype("string")
            cells = cells.merge(
                state_labels, on=["source_cell_type", "source_state"], how="left", validate="many_to_one"
            )
            cells["state"] = cells["state"].fillna(UNRESOLVED_STATE)
            cells.loc[cells.cell_type.eq(UNRESOLVED_TYPE), "state"] = UNRESOLVED_STATE
        datasets[name] = align_atlas_counts(libraries, cells, cohort)
    return AtlasInputs(datasets, audit)
