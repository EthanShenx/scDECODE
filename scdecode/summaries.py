"""Streaming donor-by-condition summaries on a frozen type/state dictionary."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from .core import Schema, correlation_to_gft


@dataclass(frozen=True)
class DonorSummaries:
    obs: pd.DataFrame
    counts: np.ndarray
    mean: np.ndarray
    log_sd: np.ndarray
    dependence: np.ndarray

    def take(self, rows, *, obs=None):
        return DonorSummaries(
            self.obs.iloc[rows].reset_index(drop=True) if obs is None else obs,
            self.counts[rows],
            self.mean[rows],
            self.log_sd[rows],
            self.dependence[rows],
        )


def select_orthologs(var_names, orthologs, *, species, reference_column="ortholog_id"):
    """Return columns in the order of an explicit, versioned one-to-one map."""
    names = pd.Index(var_names).astype(str)
    if not names.is_unique:
        raise ValueError("feature IDs must be unique")
    if species not in orthologs or reference_column not in orthologs:
        raise ValueError("ortholog map lacks the species or ortholog identifier")
    identifiers = orthologs[reference_column]
    mapped = orthologs[species]
    if identifiers.isna().any() or mapped.isna().any():
        raise ValueError("ortholog map contains missing IDs")
    if not identifiers.is_unique or not mapped.is_unique:
        raise ValueError("ortholog map must be one-to-one")
    positions = names.get_indexer(mapped.astype(str))
    if (positions < 0).any():
        raise ValueError(f"{int((positions < 0).sum())} mapped {species} features are absent")
    return positions


def _normalise(matrix, genes, background, depth):
    values = matrix[:, genes].astype(float, copy=False)
    if background is None:
        return values
    background_values = matrix[:, background]
    background_data = background_values.data if sparse.issparse(background_values) else background_values
    value_data = values.data if sparse.issparse(values) else values
    if (background_data < 0).any() or (value_data < 0).any():
        raise ValueError("absolute count normalization requires nonnegative values")
    size = np.asarray(background_values.sum(axis=1)).ravel()
    if not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("reserved normalization genes must have a positive total in each retained cell")
    if sparse.issparse(values):
        values = values.multiply((depth / size)[:, None]).tocsr()
        values.data = np.log1p(values.data)
        return values
    return np.log1p(values * (depth / size)[:, None])


def summarize(
    matrix,
    cell_obs,
    schema: Schema,
    *,
    gene_columns=None,
    normalization_columns=None,
    normalization_depth=1000.0,
    unit_columns=("species", "condition", "donor_id"),
    covariates=("study",),
    type_column="cell_type",
    state_column="state",
    min_cells=12,
    shrinkage=0.1,
    sd_floor=1e-3,
    chunk_size=4096,
):
    """Pool technical libraries within donor/arm and stream sufficient statistics.

    The matrix may be dense, sparse, or a sliceable backed AnnData matrix.
    With no normalization columns, it must already be on the declared analysis
    scale. External technical offsets can be applied before calling this function.
    """
    if min_cells < 2 or chunk_size < 1 or not 0 < shrinkage <= 1 or sd_floor <= 0:
        raise ValueError("invalid cell support, chunk size, shrinkage, or SD floor")
    if len(matrix.shape) != 2 or matrix.shape[0] != len(cell_obs):
        raise ValueError("matrix and cell metadata must have the same row count")
    if len(cell_obs) == 0:
        raise ValueError("there are no cells to summarize")
    genes = np.arange(len(schema.genes)) if gene_columns is None else np.asarray(gene_columns, dtype=int)
    if genes.shape != (len(schema.genes),) or len(set(genes)) != len(genes):
        raise ValueError("gene_columns must match unique schema genes in order")
    if np.any((genes < 0) | (genes >= matrix.shape[1])):
        raise ValueError("gene columns are out of bounds")
    background = None if normalization_columns is None else np.asarray(normalization_columns, dtype=int)
    if background is not None and (
        background.ndim != 1 or not len(background) or np.intersect1d(genes, background).size
        or len(set(background)) != len(background) or np.any((background < 0) | (background >= matrix.shape[1]))
        or not np.isfinite(normalization_depth) or normalization_depth <= 0
    ):
        raise ValueError("normalization columns must be distinct, reserved features with positive target depth")

    keys = [*unit_columns, *covariates, type_column, state_column]
    obs = cell_obs.loc[:, keys].reset_index(drop=True)
    if obs[list(unit_columns) + [type_column, state_column]].isna().any().any():
        raise ValueError("donor, condition, type, and state labels must be recorded")
    grouped = obs.groupby(list(unit_columns), sort=False, observed=True)
    donor_codes = grouped.ngroup().to_numpy()
    donor_obs = grouped[list(covariates)].first().reset_index() if covariates else grouped.size().reset_index().drop(columns=0)
    for covariate in covariates:
        if (grouped[covariate].nunique(dropna=False) > 1).any():
            raise ValueError(f"{covariate} varies within donor/condition. Apply library-specific adjustment or stratify upstream.")
    labels = {(kind, state): position for position, (kind, state) in enumerate(schema.flat_states)}
    state_codes = np.fromiter(
        (labels.get((kind, state), -1) for kind, state in zip(obs[type_column], obs[state_column])),
        dtype=np.intp, count=len(obs),
    )
    if (state_codes < 0).any():
        raise ValueError("every cell must be assigned a registered type/state, including unresolved states")
    n_states = len(labels)
    row_codes = donor_codes * n_states + state_codes
    n_rows = len(donor_obs) * n_states
    counts = np.bincount(row_codes, minlength=n_rows)
    running_mean = np.zeros((n_rows, len(genes)))
    squares = np.zeros_like(running_mean)
    accumulated = np.zeros(n_rows, dtype=np.int64)
    cross = np.zeros((n_rows, len(schema.edges)))
    module_edges = []
    start = 0
    for module in schema.modules:
        if len(module) > 1:
            pairs = np.tril_indices(len(module), k=-1)
            module_edges.append((np.asarray(module), pairs, slice(start, start + len(pairs[0]))))
            start += len(pairs[0])
    for lo in range(0, len(obs), chunk_size):
        hi = min(lo + chunk_size, len(obs))
        block = _normalise(matrix[lo:hi], genes, background, normalization_depth)
        finite_values = block.data if sparse.issparse(block) else block
        if not np.isfinite(finite_values).all():
            raise ValueError("expression contains nonfinite values")
        codes = row_codes[lo:hi]
        order = np.argsort(codes, kind="stable")
        labels_in_batch, starts = np.unique(codes[order], return_index=True)
        ends = np.r_[starts[1:], len(order)]
        for key, left, right in zip(labels_in_batch, starts, ends):
            if counts[key] < min_cells:
                continue
            part = block[order[left:right]]
            # Sparse products are efficient on the normalized scale. Work in
            # centered dense coordinates for high-offset input to avoid
            # subtracting nearly equal huge moments.
            if sparse.issparse(part) and part.nnz and np.max(np.abs(part.data)) > 1e5:
                part = part.toarray()
            n = right - left
            batch_mean = np.asarray(part.sum(axis=0)).ravel() / n
            change = batch_mean - running_mean[key]
            merged = accumulated[key] + n
            correction = n * (accumulated[key] / merged)
            running_mean[key] += (n / merged) * change
            accumulated[key] = merged
            if sparse.issparse(part):
                centered = None
                batch_squares = np.asarray(part.power(2).sum(axis=0)).ravel() - n * batch_mean**2
            else:
                centered = part - batch_mean
                batch_squares = np.einsum("ij,ij->j", centered, centered)
            squares[key] += batch_squares + correction * change**2
            for module, pairs, edge_slice in module_edges:
                local = part[:, module] if centered is None else centered[:, module]
                gram = local.T @ local
                if sparse.issparse(gram):
                    gram = gram.toarray()
                first, second = module[pairs[0]], module[pairs[1]]
                batch_cross = gram[pairs]
                if centered is None:
                    batch_cross -= n * batch_mean[first] * batch_mean[second]
                cross[key, edge_slice] += batch_cross + correction * change[first] * change[second]

    means = np.full_like(running_mean, np.nan)
    log_sd = np.full_like(running_mean, np.nan)
    dependence = np.full_like(cross, np.nan)
    for key in np.flatnonzero(counts >= min_cells):
        n = counts[key]
        mean = running_mean[key]
        variance = np.maximum(squares[key] / (n - 1), 0)
        sd = np.maximum(np.sqrt(variance), sd_floor)
        means[key] = mean
        log_sd[key] = np.log(sd)
        for module, pairs, edge_slice in module_edges:
            covariance = cross[key, edge_slice] / (n - 1)
            scaled = covariance / (sd[module[pairs[0]]] * sd[module[pairs[1]]])
            correlation = np.eye(len(module))
            correlation[pairs] = (1 - shrinkage) * scaled
            correlation[pairs[1], pairs[0]] = correlation[pairs]
            dependence[key, edge_slice] = correlation_to_gft(correlation)
    return DonorSummaries(
        donor_obs,
        counts.reshape(-1, n_states),
        means.reshape(-1, n_states, len(genes)),
        log_sd.reshape(-1, n_states, len(genes)),
        dependence.reshape(len(donor_obs), n_states, len(schema.edges)),
    )
