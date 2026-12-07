"""Raw-count AnnData entry point for the labelled population comparison."""

from numbers import Integral

import numpy as np
import pandas as pd
from scipy import sparse

from .correspondence import StateMapping, anchor_state_mappings, identity_state_mapping
from .molecular_sampling import donor_molecular_summary, transcript_law
from .pipeline import (
    UNRESOLVED_STATE, UNRESOLVED_TYPE, _analysis_obs, _discovery_masks, _matrix,
    _ortholog_columns, _unique_roles,
)
from .shallow import shallow_cell_laws
from .population import DonorPopulation, compare_donor_populations


def _registered(levels):
    labels = []
    for kind, states in levels.items():
        if (not isinstance(kind, str) or not kind.strip() or isinstance(states, str)
                or any(not isinstance(s, str) or not s.strip() for s in states)):
            raise ValueError("state_levels requires a type-to-state-list dictionary")
        labels.extend((kind, s) for s in states)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("State dictionaries require distinct (type, state) pairs")
    return tuple(labels)


def _state_axes(tables, state_levels, native_state_levels, species, anchor_options, discovery):
    if state_levels is not None and native_state_levels is not None:
        raise ValueError("Specify either shared state_levels or species-specific native_state_levels")
    if native_state_levels is not None:
        if set(native_state_levels) != set(species):
            raise ValueError("native_state_levels must register both species")
        axes = tuple(_registered(native_state_levels[s]) for s in species)
    elif state_levels is not None:
        axes = (_registered(state_levels),) * 2
    elif discovery is not None:
        # Freeze every label before looking at estimation donors, including the
        # private catch-all labels for new states and types.
        training = [{(k, UNRESOLVED_STATE if k == UNRESOLVED_TYPE else s)
                     for k, s in zip(obs.cell_type[mask], obs.state[mask], strict=True)}
                    for obs, mask in zip(tables, discovery, strict=True)]
        if anchor_options is None:
            training = [training[0] | training[1]] * 2
        axes = []
        for known, obs in zip(training, tables, strict=True):
            kinds = {k for k, _ in known}
            dictionary = known | {(k, UNRESOLVED_STATE) for k in kinds}
            dictionary.add((UNRESOLVED_TYPE, UNRESOLVED_STATE))
            axes.append(tuple(sorted(dictionary)))
            new_type = ~obs.cell_type.isin(kinds) | (obs.cell_type == UNRESOLVED_TYPE)
            new_label = ~pd.MultiIndex.from_frame(obs[["cell_type", "state"]]).isin(dictionary)
            obs.loc[new_type, "cell_type"] = UNRESOLVED_TYPE
            obs.loc[new_label | new_type, "state"] = UNRESOLVED_STATE
        return tuple(axes)
    else:
        # A recognized biological state may have gone undetected in either species.
        observed = [set(zip(obs.cell_type, obs.state)) for obs in tables]
        axes = (tuple(sorted(observed[0] | observed[1])),) * 2
    for axis, obs in zip(axes, tables, strict=True):
        found = set(zip(obs.cell_type, obs.state))
        if found - set(axis):
            raise ValueError(f"Observed states outside the registered dictionary: {sorted(found - set(axis))!r}")
    return axes


def _anchor_centers(matrix, obs, discovery, columns, states, bookkeeping_states, source_rows):
    anchor, normalizer = columns
    sums = np.zeros((len(states), len(anchor)))
    donors = np.zeros(len(states), dtype=int)
    index = {state: i for i, state in enumerate(states)}
    rows = np.flatnonzero(discovery)
    work = obs.iloc[rows]
    for (kind, state, donor), group in work.groupby(["cell_type", "state", "donor_id"], observed=True).indices.items():
        data = matrix[source_rows[rows[np.sort(group)]], :]
        counts = data[:, np.r_[anchor, normalizer]]
        counts = counts.toarray() if sparse.issparse(counts) else counts
        if (not np.isfinite(counts).all() or (counts < 0).any() or (np.floor(counts) != counts).any()):
            raise ValueError("Anchor calibration requires integer UMI counts")
        totals = np.asarray(counts, dtype=float).sum(axis=1)
        keep = totals > 0
        if keep.any():
            i = index[kind, state]
            sums[i] += (counts[keep, :len(anchor)] / totals[keep, None]).mean(axis=0)
            donors[i] += 1
    centers = np.divide(sums, donors[:, None], out=np.zeros_like(sums), where=donors[:, None] > 0)
    status = []
    for (kind, state), n in zip(states, donors, strict=True):
        tokens = state.split("::")
        role = tokens[1] if len(tokens) > 1 else tokens[0]
        if (kind, state) in bookkeeping_states:
            reason = "bookkeeping_state"
        elif (kind == UNRESOLVED_TYPE or role in {
            UNRESOLVED_STATE, "unresolved", "unmatched", "healthy_unmatched", "novel_unmatched"
        }):
            reason = "unresolved_annotation"
        elif n == 0:
            reason = "no_discovery_profile"
        else:
            reason = "eligible"
        status.append(reason)
    return centers, donors, status


def _estimate_donors(matrix, obs, selected, axis, columns, fields, depth, max_outcomes, draws, rng, source_rows):
    molecular, normalization, _ = columns
    state_index = {key: i for i, key in enumerate(axis)}
    donors, laws, qc, diagnostics, replicates = [], [], [], [], []
    missing_mass, missing_replicates = [], []
    shallow, shallow_draws = [], []
    positions = np.flatnonzero(selected)
    cells = obs.iloc[positions]
    grouped = cells.groupby(["donor_id", "condition"], observed=True, sort=False)
    for (donor, condition), group in grouped.indices.items():
        rows = positions[np.sort(group)]
        meta = obs.iloc[rows]
        if fields and (meta[list(fields)].isna().any().any() or (meta[list(fields)].nunique() != 1).any()):
            raise ValueError(f"Donor-arm covariates must be complete and constant within {donor!r}, arm {condition}")
        # Read one donor at a time, including with a backed count matrix.
        law = transcript_law(matrix[source_rows[rows], :], molecular, normalization_columns=normalization,
                             depth=depth, max_outcomes=max_outcomes)
        n = len(rows)
        measured = int(law.eligible.sum())
        label = {"species": str(meta.species.iloc[0]), "donor_id": donor, "condition": int(condition)}
        qc.append({**label, "input_cells": n, "occupancy_cells": n, "eligible_cells": measured,
                   "molecular_observed_cells": measured, "molecular_missing_cells": n - measured,
                   "cell_resampling_degenerate": bool(n == 1)})
        mass = np.zeros((len(axis), len(law.outcomes)))
        missing = np.zeros(len(axis))
        if draws:
            # Resample all captured cells. A low-depth cell contributes its known
            # label and its missing molecular mass in the very same draw.
            sampled = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
            bootstrap_mass = np.zeros((draws, *mass.shape))
            bootstrap_missing = np.zeros((draws, len(axis)))
        for key, idx in meta.groupby(["cell_type", "state"], observed=True, sort=False).indices.items():
            j = state_index[key]
            state_law = law.subset(idx)
            summary = donor_molecular_summary(state_law)
            missing[j] = (len(idx) - summary.n_eligible) / n
            if summary.n_eligible:
                mass[j] = summary.n_eligible / n * summary.probabilities
            if draws:
                bootstrap_mass[:, j] = sampled[:, idx] @ state_law.probabilities / n
                bootstrap_missing[:, j] = sampled[:, idx[~state_law.eligible]].sum(axis=1) / n
            diagnostics.append({**label, "cell_type": key[0], "state": key[1], **summary.to_dict()})
        state_ids = np.array([state_index[pair] for pair in zip(meta.cell_type, meta.state)])
        group_laws, group_draws = {}, {}
        for library_depth, indices, probabilities in shallow_cell_laws(law):
            table = np.zeros((len(axis), probabilities.shape[1]))
            np.add.at(table, state_ids[indices], probabilities / n)
            group_laws[library_depth] = table
            if draws:
                sampled_table = np.zeros((draws, *table.shape))
                for j in np.unique(state_ids[indices]):
                    use = state_ids[indices] == j
                    sampled_table[:, j] = sampled[:, indices[use]] @ probabilities[use] / n
                group_draws[library_depth] = sampled_table
        shallow.append(group_laws)
        shallow_draws.append(group_draws)
        donors.append({**label, **meta.iloc[0][list(fields)].to_dict()})
        laws.append(mass)
        missing_mass.append(missing)
        if draws:
            replicates.append(bootstrap_mass)
            missing_replicates.append(bootstrap_missing)
    if not donors:
        raise ValueError("No estimation donors have cells meeting the fixed occupancy criterion")
    def stack_groups(donors, axis):
        stacked = {}
        for k in sorted({k for dy in donors for k in dy}):
            template = next(dy[k] for dy in donors if k in dy)
            stacked[k] = np.stack([dy[k] if k in dy else np.zeros_like(template) for dy in donors], axis=axis)
        return stacked

    return (pd.DataFrame(donors), np.stack(laws), qc, diagnostics, law.outcomes,
            np.stack(replicates, axis=1) if draws else None, np.stack(missing_mass),
            np.stack(missing_replicates, axis=1) if draws else None, stack_groups(shallow, 0),
            stack_groups(shallow_draws, 1) if draws else None)


def _occupancy_rows(dataset, column):
    if column is None:
        return np.arange(dataset.n_obs)
    if not isinstance(column, str) or column not in dataset.obs:
        raise ValueError("occupancy_qc_column must name a precomputed Boolean obs field in both species")
    flag = dataset.obs[column]
    if not pd.api.types.is_bool_dtype(flag) or flag.isna().any():
        raise ValueError("The occupancy QC field must be Boolean and complete for every captured cell")
    rows = np.flatnonzero(flag.to_numpy(dtype=bool))
    if not len(rows):
        raise ValueError("No cells pass the fixed occupancy criterion in one species")
    return rows


def run_population_anndata(
    first, second, orthologs, *, molecular_genes, normalization_genes, species=("human", "mouse"),
    state_column="state", state_levels=None, native_state_levels=None, bookkeeping_states=(),
    unmatched_states=(), occupancy_qc_column=None,
    covariates=(), covariate_breaks=None, study=None, target=None, min_donors=2,
    depth=3, max_outcomes=4096, layer=None, mappings=None, anchor_genes=(), anchor_options=None,
    discovery_units=None, confidence=0.95, split_repeats=16, cell_draws=32, seed=0, resolution_options=None,
):
    """Fit the standardized distributional response on annotated, integer-count AnnData.

    Count all input cells toward occupancy or supply a precomputed Boolean
    occupancy_qc_column defined independently of the scored features. Apply this
    cohort rule before dictionary learning and donor estimation. Short libraries
    contribute their labels and observed one- and two-transcript laws.
    Covariates use exact common strata. Optional internal cut points create left-closed
    intervals, numbered from zero. Include study only if its labels describe comparable
    strata. A mapping uses native states in registry order (sorted pairs if inferred).
    Provide explicit fixed kernels or learn a graph of admissible fine labels
    from held-out conserved anchors. Annotated identity uses shared (type, state)
    labels by default.
    Simultaneous inference requires registered axes or independent discovery
    units. Discovery freezes the dictionary with private catch-all labels for
    new held-out states. An observed-only dictionary returns point estimates
    and an explicit inference status.
    """
    if (len(species) != 2 or len(set(species)) != 2 or
            any(not isinstance(s, str) or not s.strip() or s == "ortholog_id" for s in species)):
        raise ValueError("Supply two distinct species names matching the ortholog registry")
    if isinstance(covariates, str):
        raise ValueError("covariates must be a sequence of column names")
    fields = (*covariates, *((study,) if study else ()))
    if len(set(fields)) != len(fields) or set(fields) & {"species", "donor_id", "condition", "state", state_column,
                                                        "cell_type", "weight"}:
        raise ValueError("Target covariates must be distinct from identifiers and weight")
    if not isinstance(depth, Integral) or isinstance(depth, bool) or depth < 1:
        raise ValueError("Transcript depth must be a positive integer")
    if isinstance(cell_draws, bool) or not isinstance(cell_draws, Integral) or cell_draws == 1 or cell_draws < 0:
        raise ValueError("cell_draws must be zero or an integer of at least two")
    rng = np.random.default_rng(seed)
    if (anchor_options is not None and mappings is not None) or bool(anchor_genes) != (anchor_options is not None):
        raise ValueError("Anchor-based mapping requires anchor_genes and anchor_options together, or supply fixed mappings")
    roles = _unique_roles((molecular_genes, normalization_genes, anchor_genes))
    if not roles[0] or not roles[1]:
        raise ValueError("Specify a molecular ortholog panel and reserved normalization orthologs")
    datasets = (first, second)
    cols = _ortholog_columns(orthologs, [d.var_names for d in datasets], roles, species)
    source_rows = tuple(_occupancy_rows(d, occupancy_qc_column) for d in datasets)
    tables = tuple(_analysis_obs(d if len(rows) == d.n_obs else d[rows, :], s, list(fields), state_column, False)
                   for s, d, rows in zip(species, datasets, source_rows, strict=True))
    cuts = dict(covariate_breaks or {})
    for field, edges in cuts.items():
        edges = np.asarray(edges, dtype=float)
        if (field not in fields or edges.ndim != 1 or not edges.size or not np.isfinite(edges).all()
                or (np.diff(edges) <= 0).any()):
            raise ValueError("Supply strictly increasing finite internal cut points for a declared covariate")
        for obs in tables:
            values = pd.to_numeric(obs[field], errors="raise")
            if not np.isfinite(values).all():
                raise ValueError(f"Numeric target covariate {field!r} must be finite")
            obs[field] = np.searchsorted(edges, values, side="right")
    discovery = _discovery_masks(tables, discovery_units)
    axes = _state_axes(tables, state_levels, native_state_levels, species, anchor_options, discovery)
    if state_levels is not None or native_state_levels is not None:
        dictionary_source = "registered"
    elif discovery is not None:
        dictionary_source = "independent_discovery"
    else:
        dictionary_source = "observed_annotations"
    unused = tuple(tuple(key) for key in bookkeeping_states)
    for obs in tables:
        if set(zip(obs.cell_type, obs.state)) & set(unused):
            raise ValueError("A declared bookkeeping state contains observed cells")
    if set(unused) - set(axes[0]) - set(axes[1]):
        raise ValueError("Bookkeeping states must be registered")
    matrices = [_matrix(d, layer) for d in datasets]
    anchor_report = None
    if anchor_options is not None:
        if discovery is None:
            raise ValueError("Provide independent discovery_units to learn correspondence from anchors")
        prototypes = [_anchor_centers(m, o, mask, (c[2], c[1]), state, unused, rows)
                      for m, o, mask, c, state, rows in zip(matrices, tables, discovery, cols, axes, source_rows, strict=True)]
        eligible = [np.array(p[2]) == "eligible" for p in prototypes]
        mappings = anchor_state_mappings(
            prototypes[0][0], prototypes[1][0],
            left_types=[s[0] for s in axes[0]], right_types=[s[0] for s in axes[1]],
            left_eligible=eligible[0], right_eligible=eligible[1], **anchor_options,
        )
        anchor_report = {"genes": roles[2], "options": anchor_options,
                         "centers": [[row.tolist() if n else None for row, n in zip(p[0], p[1], strict=True)]
                                     for p in prototypes],
                         "discovery_donors_per_state": [p[1] for p in prototypes],
                         "anchor_status_per_state": [p[2] for p in prototypes],
                         "private_state_rule": "Rows without an eligible discovery anchor retain species-specific "
                                               "mass. Explicit candidate maps can represent other correspondences."}
    elif mappings is not None:
        mappings = tuple(StateMapping(**m) if isinstance(m, dict) else m for m in mappings)
    if unmatched_states:
        if mappings is not None:
            raise ValueError("Use unmatched_states with annotated label matching, or encode private rows in the kernels")
        unmatched = tuple(tuple(pair) for pair in unmatched_states)
        if set(unmatched) - set(axes[0]) - set(axes[1]):
            raise ValueError("Register each explicitly unmatched (type, state) pair")
        mappings = [identity_state_mapping(*axes, unmatched_states=unmatched)]

    qc, diagnostics, populations = [], [], []
    for i, name in enumerate(species):
        selected = np.ones(len(tables[i]), dtype=bool) if discovery is None else ~discovery[i]
        obs, joint, quality, moments, outcomes, replicates, missing, missing_draws, shallow, shallow_draws = _estimate_donors(
            matrices[i], tables[i], selected, axes[i], cols[i], fields, depth, max_outcomes, cell_draws, rng,
            source_rows[i])
        populations.append(DonorPopulation(name, obs, axes[i], joint, tuple(s for s in unused if s in axes[i]),
                                           replicates, missing, missing_draws, shallow, shallow_draws))
        if occupancy_qc_column is not None:
            original = datasets[i].obs
            input_counts = original.groupby(
                [original.donor_id.astype("string").str.strip(), original.condition], observed=True
            ).size()
            for row in quality:
                row["input_cells"] = int(input_counts[row["donor_id"], row["condition"]])
        qc.extend(quality)
        diagnostics.extend(moments)
    if confidence is not None and not 0 < confidence < 1:
        raise ValueError("Confidence must lie strictly between zero and one")
    inference_status = {"status": "available" if confidence is not None else "not_requested",
                        "requested_confidence": confidence, "reason": None}
    if confidence is not None and dictionary_source == "observed_annotations":
        inference_status.update(status="unavailable", reason="The estimation cells determined the state "
                                "dictionary. Simultaneous donor coverage requires registered state levels "
                                "or a dictionary frozen on independent discovery donors.")
    result = compare_donor_populations(*populations, covariates=fields, target=target, mappings=mappings,
                                       outcomes=outcomes, min_donors=min_donors,
                                       confidence=confidence if inference_status["status"] == "available" else None,
                                       split_repeats=split_repeats, seed=seed, resolution_options=resolution_options)
    result.update(molecular_genes=roles[0], normalization_genes=roles[1], depth=int(depth), outcomes=outcomes,
                  qc=qc, donor_state_moments=diagnostics, anchor_calibration=anchor_report,
                  settings={"min_donors": min_donors, "target": target, "confidence": confidence,
                            "cell_draws": cell_draws, "split_repeats": split_repeats, "seed": seed,
                            "layer": layer, "max_outcomes": max_outcomes},
                  occupancy_selection={"qc_column": occupancy_qc_column,
                                       "species": [{"species": s, "input_cells": d.n_obs, "occupancy_cells": len(rows)}
                                                   for s, d, rows in zip(species, datasets, source_rows, strict=True)]},
                  bookkeeping_states=unused, covariate_breaks=cuts,
                  dictionary_source=dictionary_source, inference_status=inference_status)
    return result
