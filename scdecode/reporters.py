"""Independent aliquot acquisition and held-out reporter contrast reconstruction."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import Schema, gft_to_correlation
from .estimate import fit, resample_donors, UnsupportedDesign
from .panels import reconstruct_reporters
from .summaries import DonorSummaries, summarize


UNIT_KEYS = ("species", "condition", "donor_id")


def split_aliquots(matrix, obs, schema, *, seed=42, **summary_options):
    """Split cells within donor, condition and state before constructing features."""
    rng = np.random.default_rng(seed)
    obs = obs.reset_index(drop=True)
    left = np.zeros(len(obs), dtype=bool)
    group_fields = [*UNIT_KEYS, summary_options.get("type_column", "cell_type"), summary_options.get("state_column", "state")]
    for rows in obs.groupby(group_fields, observed=True, sort=False).indices.values():
        rows = rng.permutation(rows)
        left[rows[: (len(rows) + int(rng.integers(2))) // 2]] = True
    return tuple(
        summarize(matrix[mask], obs.loc[mask], schema, **summary_options) for mask in (left, ~left)
    )


def _align(left, right):
    ids = pd.MultiIndex.from_frame(left.obs.loc[:, UNIT_KEYS])
    target = pd.MultiIndex.from_frame(right.obs.loc[:, UNIT_KEYS])
    rows = ids.get_indexer(target)
    if (rows < 0).any() or len(ids) != len(target):
        raise UnsupportedDesign("each donor-condition must contribute cells to both aliquots")
    return left.take(rows)


def _study_design(discovery, validation, covariates):
    # Include saturated species-condition cell means, then common covariates.
    columns = [np.column_stack([(obs["species"].astype(str) + "|" + obs["condition"].astype(str)) == label
                               for label in sorted(set(discovery["species"].astype(str) + "|" + discovery["condition"].astype(str)))])
               for obs in (discovery, validation)]
    for name in covariates:
        a, b = discovery[name], validation[name]
        if a.isna().any() or b.isna().any():
            raise UnsupportedDesign(f"reporter design covariate {name} is missing")
        if a.dtype.kind in "iuf":
            center = a.mean()
            scale = a.std(ddof=0)
            if scale > 0:
                columns = [np.column_stack((part, (col - center) / scale)) for part, col in zip(columns, (a, b))]
        else:
            levels = sorted(a.unique(), key=str)
            if set(b) - set(levels):
                raise UnsupportedDesign(f"reporter design covariate {name} has unseen validation levels")
            columns = [np.column_stack((part, *(col == level for level in levels[1:]))) for part, col in zip(columns, (a, b))]
    return tuple(columns)


def _physical_edges(values, schema, retained):
    """Read pair correlations. A pair statistic uses only its two observed genes."""
    pieces = []
    start = 0
    for module in schema.modules:
        n_edges = len(module) * (len(module) - 1) // 2
        block = np.array([edge for edge in retained if start <= edge < start + n_edges], dtype=int)
        if len(block):
            lower = np.tril_indices(len(module), k=-1)
            positions = block - start
            for edge, row, col in zip(block, lower[0][positions], lower[1][positions]):
                # Recover observed Pearson coordinates from the stored chart.
                scores = np.full(values.shape[0], np.nan)
                for index in np.flatnonzero(np.isfinite(values[:, start:start + n_edges]).all(axis=1)):
                    scores[index] = gft_to_correlation(values[index, start:start + n_edges], len(module))[row, col]
                pieces.append((edge, scores))
        start += n_edges
    return [value for _, value in sorted(pieces)]


def _input(aliquot, schema, state, panel, panel_edges):
    pieces = [aliquot.mean[:, state, panel], aliquot.log_sd[:, state, panel]]
    if panel_edges:
        pieces += _physical_edges(aliquot.dependence[:, state], schema, panel_edges)
    return np.column_stack(pieces)


def _identifiers(obs):
    return list(obs.loc[:, UNIT_KEYS].itertuples(index=False, name=None))


@dataclass(frozen=True)
class ReporterEvaluation:
    scores: dict
    bootstrap_intervals: dict
    states: dict
    successful_draws: int
    coordinates: tuple[dict, ...] = ()


def _effects(observed, baseline, predicted, fitted, *, study, covariates, min_donors, reference_weight,
             coordinates=None):
    weights = (.5,) if reference_weight == .5 else (.5, reference_weight)
    results = [
        fit(value, fitted.schema, species=fitted.species, covariates=covariates, study=study,
            min_donors=min_donors, metric=fitted.metric, fixed_controls=fitted.controls, references=weights)
        .reference_results[reference_weight]
        for value in (observed, baseline, predicted)
    ]
    target_vectors = [{"overall": part.delta, **part.source_vectors} for part in results]
    if coordinates is not None:
        from .viz_data import metric_coordinates

        metric = results[0].metric
        layout = tuple(metric_coordinates(metric.schema, metric.owners, metric.families))
    output = {}
    for name in target_vectors[0]:
        truth, null, prediction = (part[name] for part in target_vectors)
        baseline_error = float(np.sum((truth - null)**2))
        prediction_error = float(np.sum((truth - prediction)**2))
        output[name] = {
            "baseline_error": baseline_error,
            "prediction_error": prediction_error,
            "relative_improvement": 1 - prediction_error / baseline_error if baseline_error > 1e-14 else None,
        }
        if coordinates is not None:
            for index, (_, cell_type, state, genes, family, module) in enumerate(layout):
                # Captured occupancy is given to both predictors. Only molecular
                # reporters evaluate the panel against independent measurements.
                if not genes:
                    continue
                label = f"{cell_type} / {state} / {' × '.join(genes)} / {family}"
                coordinates.append({
                    "coordinate": label, "source": name,
                    "observed": float(truth[index]), "reconstructed": float(prediction[index]),
                    "baseline": float(null[index]), "independent": True,
                    "improvement": output[name]["relative_improvement"],
                    "cell_type": cell_type, "state": state, "gene": genes[0],
                    "gene_b": genes[1] if len(genes) == 2 else None, "module": module,
                })
    return output


def evaluate_reporter_panel(
    discovery, validation, schema, panel, reporter_modules, *, covariates=(),
    study="study", min_donors=3, n_resamples=0, seed=123, alpha=.1, reference_weight=.5,
    capture_coordinates=False,
):
    """Evaluate a frozen panel on the same decomposed estimand in reserved modules.

    Each split is an independently constructed (input, reporter) aliquot tuple.
    The observed and two predicted evaluation datasets share reporter-aliquot
    cell counts and state masks. Their molecular differences are evaluated on
    the discovery-trained reference and metric. Enable ``capture_coordinates``
    to retain matched molecular coordinates from the held-out point estimates.
    """
    panel = tuple(sorted(set(panel)))
    reporter_modules = tuple(tuple(module) for module in reporter_modules)
    if not panel or not reporter_modules or not set(reporter_modules) <= set(schema.modules):
        raise ValueError("choose a nonempty panel and prespecified whole reporter modules")
    if len(set(reporter_modules)) != len(reporter_modules) or any(gene < 0 or gene >= len(schema.genes) for gene in panel):
        raise ValueError("reporter modules must be unique and panel gene indices must be valid")
    reporter_modules = tuple(module for module in schema.modules if module in reporter_modules)
    reporters = tuple(gene for module in reporter_modules for gene in module)
    if set(panel) & set(reporters):
        raise ValueError("panel and reporter modules must be disjoint")
    edges = [k for k, (i, j) in enumerate(schema.edges) if i in panel and j in panel]
    target_edges = [k for k, (i, j) in enumerate(schema.edges) if i in reporters and j in reporters]
    gene_position = {gene: i for i, gene in enumerate(reporters)}
    reporter_schema = Schema(
        schema.types, schema.states, tuple(schema.genes[g] for g in reporters),
        tuple(tuple(gene_position[g] for g in module) for module in reporter_modules), schema.supported,
    )
    a_train, b_train = discovery
    a_test, b_test = validation
    a_train, a_test = _align(a_train, b_train), _align(a_test, b_test)
    seen = {(row.species, row.donor_id) for row in b_train.obs.itertuples()}
    held_out = {(row.species, row.donor_id) for row in b_test.obs.itertuples()}
    if seen & held_out:
        raise ValueError("discovery and validation must have disjoint biological replicates")

    def restrict(summary):
        return DonorSummaries(summary.obs, summary.counts, summary.mean[:, :, reporters].copy(),
                              summary.log_sd[:, :, reporters].copy(), summary.dependence[:, :, target_edges].copy())

    train, truth = restrict(b_train), restrict(b_test)
    baseline, predicted = restrict(b_test), restrict(b_test)
    panel_owners = [(gene,) for gene in panel] * 2 + [schema.edges[k] for k in edges]
    owners = [(gene,) for gene in reporters] * 2 + [schema.edges[k] for k in target_edges]
    state_results = {}
    for state in np.flatnonzero(schema.supported):
        inputs = [_input(part, schema, state, panel, edges) for part in (a_train, a_test)]
        targets = [
            np.column_stack((part.mean[:, state], part.log_sd[:, state], part.dependence[:, state]))
            for part in (train, truth)
        ]
        valid = [
            np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1) & obs.loc[:, list(covariates)].notna().all(axis=1)
            for x, y, obs in zip(inputs, targets, (train.obs, truth.obs))
        ]
        for part, mask in zip((train, truth, baseline, predicted), (valid[0], valid[1], valid[1], valid[1])):
            part.mean[~mask, state] = np.nan
            part.log_sd[~mask, state] = np.nan
            part.dependence[~mask, state] = np.nan
        if not valid[0].any() or not valid[1].any():
            continue
        try:
            d_train, d_test = (part.obs.loc[mask].copy() for part, mask in zip((train, truth), valid))
            known_study = study is not None and set(d_test[study]) <= set(d_train[study])
            decoder_covariates = (*covariates, study) if known_study else covariates
            design = _study_design(d_train, d_test, decoder_covariates)
            ids = (_identifiers(d_train), _identifiers(d_test))
            decoder = reconstruct_reporters(
                inputs[0][valid[0]], targets[0][valid[0]], inputs[1][valid[1]], targets[1][valid[1]],
                discovery_design=design[0], validation_design=design[1],
                discovery_ids=ids[0], validation_ids=ids[1],
                discovery_groups=[(sp, donor) for sp, _, donor in ids[0]],
                validation_groups=[(sp, donor) for sp, _, donor in ids[1]],
                input_owners=panel_owners, target_owners=owners, alpha=alpha,
                n_resamples=min(n_resamples, 199), seed=seed + int(state),
            )
        except (ValueError, UnsupportedDesign) as error:
            raise UnsupportedDesign(f"reporter decoder is unsupported in {schema.flat_states[state]}: {error}") from error
        state_results[schema.flat_states[state]] = {
            "study_design": "discovery_study_adjustment" if known_study else "study_transfer_without_test_cohort_intercept",
            "conditional_donor_improvement": decoder.relative_improvement,
            "donor_mean_gain_interval": decoder.mean_improvement_interval,
            "paired_sign_pvalue": decoder.paired_sign_pvalue,
        }
        for part, values in ((baseline, decoder.baseline_prediction), (predicted, decoder.panel_prediction)):
            n = len(reporters)
            part.mean[valid[1], state] = values[:, :n]
            part.log_sd[valid[1], state] = values[:, n:2*n]
            part.dependence[valid[1], state] = values[:, 2*n:]
    fitted = fit(train, reporter_schema, covariates=covariates, study=study, min_donors=min_donors, references=(.5,))
    opts = {"study": study, "covariates": covariates, "min_donors": min_donors, "reference_weight": reference_weight}
    coordinates = [] if capture_coordinates else None
    point = _effects(truth, baseline, predicted, fitted, coordinates=coordinates, **opts)
    draws = {label: [] for label in point}
    rng = np.random.default_rng(seed)
    # Share the same row resample and relabeling across all three measurements.
    tagged = truth.take(np.arange(len(truth.obs)), obs=truth.obs.assign(_row=np.arange(len(truth.obs))))
    successful = 0
    for _ in range(n_resamples):
        draw = resample_donors(tagged, rng, study)
        rows = draw.obs["_row"].to_numpy()
        copies = [part.take(rows, obs=draw.obs) for part in (truth, baseline, predicted)]
        try:
            score = _effects(*copies, fitted, **opts)
        except UnsupportedDesign:
            continue
        successful += 1
        for label, record in score.items():
            if record["relative_improvement"] is not None:
                draws[label].append(record["relative_improvement"])
    intervals = {
        label: tuple(np.quantile(values, [.025, .975])) if len(values) >= max(20, .8*n_resamples) else None
        for label, values in draws.items()
    }
    return ReporterEvaluation(point, intervals, state_results, successful, tuple(coordinates or ()))
