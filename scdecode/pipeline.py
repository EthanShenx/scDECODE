"""Public AnnData input and held-out state dictionary workflows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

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


def _analysis_obs(adata, species, covariates, state_column, learn_states):
    required = ["donor_id", "condition", "cell_type", *covariates]
    if not learn_states:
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


def _qc_and_anchors(matrix, normalizer, anchors, depth, chunk_size):
    keep = np.zeros(matrix.shape[0], dtype=bool)
    features = np.empty((matrix.shape[0], len(anchors))) if len(anchors) else None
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
        if features is not None and usable.any():
            values = _normalise(chunk[usable], anchors, normalizer, depth)
            values = values.toarray() if sparse.issparse(values) else values
            features[start:end][usable] = values
    return keep, None if features is None else features[keep]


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


def _learned_levels(obs, anchors, discovery, state_options):
    training = pd.concat([table.loc[mask] for table, mask in zip(obs, discovery, strict=True)])
    model = fit_state_dictionary(
        np.concatenate([data[mask] for data, mask in zip(anchors, discovery, strict=True)]),
        species=training["species"], donor=training["donor_id"],
        condition=training["condition"], cell_type=training["cell_type"], **state_options
    )
    levels = dict(model.labels_by_type)
    levels[UNRESOLVED_TYPE] = (UNRESOLVED_STATE,)
    for block, data in zip(obs, anchors, strict=True):
        known = block.cell_type.isin(model.labels_by_type) & block.cell_type.ne(UNRESOLVED_TYPE)
        block.loc[~known, "cell_type"] = UNRESOLVED_TYPE
        assignment = model.transform(data, species=block.species, cell_type=block.cell_type)
        block["state"] = np.where(known, assignment.labels, UNRESOLVED_STATE)
    return levels, model


def _combine(summaries: Sequence[DonorSummaries]) -> DonorSummaries:
    return DonorSummaries(
        pd.concat([item.obs for item in summaries], ignore_index=True),
        *[np.concatenate([getattr(item, field) for item in summaries])
          for field in ("counts", "mean", "log_sd", "dependence")],
    )


def run_anndata(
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
    if len(species) != 2 or len(set(species)) != 2 or not all(
        isinstance(name, str) and bool(name.strip()) and name != "ortholog_id" for name in species
    ):
        raise ValueError("Provide two distinct species and matching ortholog column names")
    genes, normalization, anchor = _unique_roles((molecular_genes, normalization_genes, anchor_genes))
    if not genes or not normalization:
        raise ValueError("Molecular and reserved normalization gene roles must be nonempty")
    if learn_states and (not anchor or discovery_units is None or state_levels is not None):
        raise ValueError("Learning states requires anchors, discovery units, and no fixed state table")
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
    fit_options = dict(fit_options or {})
    state_options = dict(state_options or {})
    chunk_size = summary_options.get("chunk_size", 4096)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    adatas = (first, second)
    matrices = tuple(_matrix(adata, layer) for adata in adatas)
    columns = _ortholog_columns(orthologs, [adata.var_names for adata in adatas], (genes, normalization, anchor), species)
    tables, retained, anchor_blocks, qc = [], [], [], []
    for adata, matrix, (gene_idx, norm_idx, anchor_idx), name in zip(
        adatas, matrices, columns, species, strict=True
    ):
        obs = _analysis_obs(adata, name, fields, state_column, learn_states)
        keep, features = _qc_and_anchors(
            matrix, norm_idx, anchor_idx if learn_states else [], normalization_depth, chunk_size
        )
        if not keep.any():
            raise ValueError(f"{name} has no cells with positive reserved normalization counts")
        qc.append(
            obs.assign(retained=keep).groupby(["species", "condition", "donor_id"])["retained"]
            .agg(input_cells="size", retained_cells="sum").reset_index()
        )
        tables.append(obs.loc[keep].copy())
        retained.append(np.flatnonzero(keep))
        anchor_blocks.append(features)
    discovery = _discovery_masks(tables, discovery_units)
    model = None
    if learn_states:
        levels, model = _learned_levels(tables, anchor_blocks, discovery, state_options)
    else:
        levels = _fixed_levels(tables, discovery, state_levels)
    statuses = None if model is None else model.status_by_label
    eligible = tuple(
        kind != UNRESOLVED_TYPE and state != UNRESOLVED_STATE and
        (statuses is None or statuses[state] in {"healthy_matched", "novel_matched"})
        for kind, states in levels.items() for state in states
    )
    schema = Schema(tuple(levels), tuple(levels.values()), genes, encoded_modules, eligible)

    def selected_summaries(masks):
        return _combine([
            summarize(
                _Rows(matrix, selected[mask]), table.loc[mask], schema, gene_columns=gene_idx,
                normalization_columns=norm_idx, normalization_depth=normalization_depth,
                covariates=fields, **summary_options
            )
            for matrix, selected, table, (gene_idx, norm_idx, _), mask in zip(
                matrices, retained, tables, columns, masks, strict=True
            )
        ])

    common = dict(species=species, covariates=covariates, study=study, min_donors=min_donors)
    training_fit = None
    if discovery is None:
        summaries = selected_summaries([np.ones(len(table), dtype=bool) for table in tables])
        result = fit(summaries, schema, **common, **fit_options)
    else:
        if {"frozen", "metric", "fixed_controls"} & set(fit_options):
            raise ValueError("A discovery split determines its frozen metric without overrides")
        training_fit = fit(selected_summaries(discovery), schema, **common, **fit_options)
        summaries = selected_summaries([~mask for mask in discovery])
        validation_options = {key: value for key, value in fit_options.items() if key != "metric_options"}
        result = fit(
            summaries, training_fit.schema, metric=training_fit.metric, frozen=True,
            fixed_controls=training_fit.controls, **common, **validation_options
        )
    qc_report = pd.concat(qc, ignore_index=True)
    qc_report["excluded_zero_depth"] = qc_report.input_cells - qc_report.retained_cells
    return AnnDataResult(result, summaries, model, training_fit, qc_report, tuple(tables))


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
