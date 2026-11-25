"""Adjusted arm profiles and uncertainty, with the biological unit as cluster."""

from dataclasses import dataclass, replace

import numpy as np

from .core import Metric, Parameters, Schema, decompose, difference, project_simplex, reference, transport_response
from .summaries import DonorSummaries

_UNSET = object()


class UnsupportedDesign(ValueError):
    """The available biological replicates do not identify a declared contrast."""


@dataclass(frozen=True)
class Design:
    rows: np.ndarray
    weights: np.ndarray
    arms: tuple[int, int]
    paired: int
    matrix: np.ndarray


@dataclass(frozen=True)
class Fit:
    schema: Schema
    metric: Metric
    species: tuple[str, str]
    controls: dict
    cases: dict
    support: dict
    reference_results: dict
    transport: str
    fixed_controls: dict | None
    covariates: tuple[str, ...]
    study: str | None
    min_donors: int

    @property
    def primary(self):
        return self.reference_results[0.5]


@dataclass(frozen=True)
class Uncertainty:
    status: str
    successful_draws: int
    attempted_draws: int
    p_value: float | None
    confidence: dict
    reference_intervals: dict
    seeds: tuple[int, ...]


def _matched_studies(obs, mask, study):
    if study is None:
        return mask
    supported = []
    for _, study_obs in obs.loc[mask].groupby(study, observed=True, sort=False):
        if study_obs["condition"].nunique() == 2:
            supported.extend(study_obs.index)
    return mask & obs.index.isin(supported)


def adjusted_design(obs, *, covariates=(), study="study", available=None, min_donors=3):
    """OLS standardization at the same observed covariate mix in both arms.

    The returned linear weights act on donor-arm rows. Repeated specimens from
    one biological unit must already be pooled within arm. Where both arms
    contain the same unit, variance estimation reuses its cluster identity.
    """
    if not obs.index.equals(obs.reset_index(drop=True).index):
        raise ValueError("design requires a contiguous donor-row index")
    if obs[["condition", "donor_id"]].isna().any().any() or not set(obs["condition"]) <= {0, 1}:
        raise ValueError("record donor IDs and encode control as 0 and disease as 1")
    if obs.duplicated(["condition", "donor_id"]).any():
        raise ValueError("a biological unit contributes at most one summary per arm")
    if len(set(covariates)) != len(covariates) or set(covariates) & {"donor_id", "condition", "species", study}:
        raise ValueError("covariates must be distinct predeclared design columns")
    fields = [*covariates, *([study] if study else [])]
    mask = obs[fields].notna().all(axis=1).to_numpy() if fields else np.ones(len(obs), bool)
    if available is not None:
        mask &= available
    mask = _matched_studies(obs, mask, study)
    for name in covariates:
        column = obs[name]
        control = column[mask & (obs["condition"] == 0)]
        disease = column[mask & (obs["condition"] == 1)]
        if not len(control) or not len(disease):
            break
        if column.dtype.kind in "iuf":
            low = max(control.min(), disease.min())
            high = min(control.max(), disease.max())
            mask &= (column.between(low, high) & np.isfinite(column)).to_numpy(dtype=bool, na_value=False)
        else:
            mask &= column.isin(set(control) & set(disease)).to_numpy()
    mask = _matched_studies(obs, mask, study)
    rows = np.flatnonzero(mask)
    kept = obs.iloc[rows]
    condition = kept["condition"].to_numpy(dtype=float)
    arms = tuple(int(np.sum(condition == level)) for level in (0, 1))
    if min(arms) < min_donors:
        raise UnsupportedDesign(f"only {arms} donor rows have both condition and covariate support")
    design_pieces = [np.ones(len(kept)), condition]
    for name in fields:
        col = kept[name]
        if col.nunique() <= 1:
            continue
        if name != study and col.dtype.kind in "iuf":
            numeric = col.to_numpy(dtype=float)
            design_pieces.append((numeric - numeric.mean()) / numeric.std())
        else:
            categories = sorted(col.unique(), key=str)
            for level in categories[1:]:
                dummy = (col == level).to_numpy(dtype=float)
                design_pieces.append(dummy - dummy.mean())
    matrix = np.column_stack(design_pieces)
    if np.linalg.matrix_rank(matrix) < matrix.shape[1] or matrix.shape[0] <= matrix.shape[1]:
        raise UnsupportedDesign("the adjusted disease model is rank deficient or has no residual degrees of freedom")
    averaged_design = np.zeros((2, matrix.shape[1]))
    averaged_design[:, 0] = 1
    averaged_design[1, 1] = 1
    weights = averaged_design @ np.linalg.pinv(matrix)
    if np.max(np.abs(weights).sum(axis=1)) > 3:
        raise UnsupportedDesign("large extrapolation weights remain after overlap checks")
    paired = len(set(kept.loc[condition == 0, "donor_id"]) & set(kept.loc[condition == 1, "donor_id"]))
    return Design(rows, weights, arms, paired, matrix)


def _standardize(design, values):
    return design.weights @ values[design.rows]


def _strata(schema):
    split = np.cumsum([len(states) for states in schema.states])
    return [slice(lo, hi) for lo, hi in zip(np.r_[0, split[:-1]], split)]


def _arm_estimates(summaries, schema, species, covariates, study, min_donors):
    strata = _strata(schema)
    species_results = {}
    for label in species:
        rows = np.flatnonzero(summaries.obs["species"].to_numpy() == label)
        unit = summaries.take(rows)
        common = adjusted_design(unit.obs, covariates=covariates, study=study, min_donors=min_donors)
        type_counts = np.column_stack([unit.counts[:, part].sum(axis=1) for part in strata])
        total = type_counts.sum(axis=1)
        if np.any(total <= 0):
            raise ValueError("every donor-arm row must contain cells")
        type_mass = tuple(project_simplex(row) for row in _standardize(common, type_counts / total[:, None]))
        state_mass = []
        state_designs = []
        for t, part in enumerate(strata):
            try:
                design = adjusted_design(
                    unit.obs, covariates=covariates, study=study,
                    available=(type_counts[:, t] > 0), min_donors=min_donors,
                )
            except UnsupportedDesign:
                state_mass.append(None)
                state_designs.append(None)
                continue
            conditional = unit.counts[design.rows, part] / type_counts[design.rows, t, None]
            state_mass.append(tuple(project_simplex(row) for row in design.weights @ conditional))
            state_designs.append(design.arms)
        molecule = []
        for state in range(schema.n_states):
            finite = np.isfinite(unit.mean[:, state]).all(axis=1)
            if not schema.supported[state]:
                molecule.append(None)
                continue
            try:
                design = adjusted_design(unit.obs, covariates=covariates, study=study, available=finite, min_donors=min_donors)
            except UnsupportedDesign:
                molecule.append(None)
                continue
            molecule.append((
                _standardize(design, unit.mean[:, state]),
                _standardize(design, unit.log_sd[:, state]),
                _standardize(design, unit.dependence[:, state]),
                design.arms,
            ))
        species_results[label] = (type_mass, state_mass, molecule, common, state_designs)
    return species_results


def _parameters(summaries, schema, species, covariates, study, min_donors, frozen):
    raw = _arm_estimates(summaries, schema, species, covariates, study, min_donors)
    supported = tuple(all(raw[label][2][i] is not None for label in species) for i in range(schema.n_states))
    if frozen and supported != schema.supported:
        raise UnsupportedDesign("validation data lack donor support for part of the frozen molecular estimand")
    schema = replace(schema, supported=supported)
    conditional_fallback = {}
    for t, states in enumerate(schema.states):
        controls = [raw[label][1][t][0] for label in species if raw[label][1][t] is not None]
        if len(controls) != len(species):
            if controls:
                conditional_fallback[t] = np.mean(controls, axis=0)
            else:
                fallback = np.zeros(len(states))
                unresolved = next((i for i, state in enumerate(states) if "unresolved" in state.lower()), None)
                dominating = np.sum(summaries.counts[:, _strata(schema)[t]], axis=0)
                fallback[int(np.argmax(dominating)) if unresolved is None else unresolved] = 1
                conditional_fallback[t] = fallback
    means = (schema.n_states, len(schema.genes))
    correlations = (schema.n_states, len(schema.edges))
    dictionaries = [{}, {}]
    support = {"conditional_state_fallback_types": tuple(schema.types[t] for t in conditional_fallback)}
    for label in species:
        masses, states, molecule, common, state_designs = raw[label]
        support[label] = {
            "arms": common.arms,
            "paired": common.paired,
            "conditional_type_arms": tuple(state_designs),
            "molecular_state_arms": tuple(None if value is None else value[3] for value in molecule),
        }
        for arm in (0, 1):
            mean = np.zeros(means)
            log_sd = np.zeros(means)
            dependence = np.zeros(correlations)
            for i in np.flatnonzero(supported):
                mean[i], log_sd[i], dependence[i] = (array[arm] for array in molecule[i][:3])
            conditional = tuple(
                conditional_fallback[t] if t in conditional_fallback else states[t][arm]
                for t in range(len(states))
            )
            dictionaries[arm][label] = Parameters(masses[arm], conditional, mean, log_sd, dependence)
    return schema, *dictionaries, support


def _training_controls(summaries, species, schema, adapted):
    strata = _strata(schema)
    output = []
    for label in species:
        rows = np.flatnonzero((summaries.obs["species"] == label) & (summaries.obs["condition"] == 0))
        for row in rows:
            count = summaries.counts[row]
            types = np.array([count[part].sum() for part in strata])
            conditional = tuple(
                count[part] / types[t] if types[t] else adapted[label].state_mass[t]
                for t, part in enumerate(strata)
            )
            output.append(Parameters(types / types.sum(), conditional, summaries.mean[row], summaries.log_sd[row], summaries.dependence[row]))
    return output


def fit(
    summaries: DonorSummaries, schema: Schema, *, species=None, covariates=(), study="study",
    min_donors=3, metric=None, frozen=False, references=(0.0, 0.25, 0.5, 0.75, 1.0),
    transport="absolute", metric_options=None, fixed_controls=None,
):
    """Fit and decompose one contrast, optionally using a discovery-frozen metric."""
    labels = tuple(summaries.obs["species"].unique()) if species is None else tuple(species)
    if len(labels) != 2 or set(labels) != set(summaries.obs["species"]):
        raise ValueError("the contrast requires exactly two species")
    if 0.5 not in references:
        raise ValueError("the primary balanced reference is required")
    schema, control, disease, support = _parameters(
        summaries, schema, labels, covariates, study, min_donors, frozen=(frozen or metric is not None),
    )
    if metric is None:
        metric = Metric.from_controls(schema, _training_controls(summaries, labels, schema, control), **(metric_options or {}))
    reference_controls = control if fixed_controls is None else fixed_controls
    changes = [difference(disease[label], control[label], transport=transport) for label in labels]
    results = {
        weight: decompose(
            schema, metric, reference(*(reference_controls[label] for label in labels), weight=weight),
            *changes, transport=transport,
        )
        for weight in references
    }
    return Fit(schema, metric, labels, control, disease, support, results, transport,
               fixed_controls, tuple(covariates), study, min_donors)


def _cluster_strata(obs, study):
    lookup = {}
    for (species, donor), group in obs.groupby(["species", "donor_id"], sort=False, observed=True):
        cohorts = tuple(sorted(group[study].astype(str).unique())) if study else ()
        key = (species, cohorts, tuple(sorted(group["condition"].unique())))
        lookup.setdefault(key, []).append(group.index.to_numpy())
    return [groups for groups in lookup.values()]


def resample_donors(summaries, rng, study="study"):
    """Resample whole units, stratified by species, study and pairing pattern."""
    selected = []
    indices = []
    counter = 0
    for groups in _cluster_strata(summaries.obs, study):
        for draw in rng.integers(0, len(groups), size=len(groups)):
            rows = groups[draw]
            selected.extend(rows)
            indices.extend([counter] * len(rows))
            counter += 1
    obs = summaries.obs.iloc[selected].reset_index(drop=True).copy()
    obs["donor_id"] = indices
    return summaries.take(np.asarray(selected), obs=obs)


def zero_detection_upper(n, *, confidence=0.95):
    """Conservative upper bound on mean captured occupancy with all-zero donors."""
    if n < 1 or not 0 < confidence < 1:
        raise ValueError("n and confidence must define a nonempty detection design")
    return float(-np.expm1(np.log1p(-confidence) / n))


def bootstrap(
    summaries, fitted: Fit, *, iterations=199, seed=42, level=0.95,
    covariates=None, study=_UNSET, min_donors=None, inference_min=12, allow_boundary=False,
):
    """Centered donor-cluster inference for the fixed interior feature map.

    Boundary resampling is disabled by default. Explicit enabling is useful for
    diagnostics only, and never produces a confirmatory p-value at a boundary.
    """
    if iterations < 1 or not 0 < level < 1:
        raise ValueError("positive bootstrap iterations and a valid confidence level are required")
    covariates = fitted.covariates if covariates is None else tuple(covariates)
    study = fitted.study if study is _UNSET else study
    min_donors = fitted.min_donors if min_donors is None else min_donors
    if (covariates, study, min_donors) != (fitted.covariates, fitted.study, fitted.min_donors):
        raise ValueError("bootstrap must reuse the fitted adjustment and donor support design")
    arms = [
        value
        for species in fitted.species
        for value in (
            fitted.support[species]["arms"],
            *fitted.support[species]["conditional_type_arms"],
            *fitted.support[species]["molecular_state_arms"],
        )
        if value is not None
    ]
    if min(map(min, arms)) < inference_min:
        return Uncertainty("insufficient_donors", 0, iterations, None, {}, {}, ())

    def has_boundary(value):
        return any((part <= 1e-10).any() for part in (value.type_mass, *value.state_mass))

    controls = fitted.controls if fitted.fixed_controls is None else fitted.fixed_controls
    responses = [difference(fitted.cases[s], fitted.controls[s], transport=fitted.transport) for s in fitted.species]
    arm_boundary = (
        bool(fitted.support["conditional_state_fallback_types"])
        or any(has_boundary(value) for table in (fitted.controls, fitted.cases) for value in table.values())
    )
    boundary_weights = set()
    for weight in fitted.reference_results:
        shared = reference(*(controls[label] for label in fitted.species), weight=weight)
        if arm_boundary or any(has_boundary(transport_response(shared, response, fitted.transport)[0]) for response in responses):
            boundary_weights.add(weight)
    boundary = .5 in boundary_weights
    if boundary and not allow_boundary:
        return Uncertainty("boundary_use_occupancy_bounds", 0, iterations, None, {}, {}, ())
    rng = np.random.default_rng(seed)
    deviations = []
    signed = []
    point = fitted.primary
    references = {weight: [] for weight in fitted.reference_results}
    seeds = rng.integers(0, 2**63 - 1, size=iterations)
    for draw in seeds:
        selection = resample_donors(summaries, np.random.default_rng(draw), study)
        try:
            estimate = fit(
                selection, fitted.schema, species=fitted.species, covariates=covariates, study=study,
                min_donors=min_donors, metric=fitted.metric, references=tuple(references), transport=fitted.transport,
                fixed_controls=fitted.fixed_controls,
            )
        except UnsupportedDesign:
            continue
        if estimate.support["conditional_state_fallback_types"] != fitted.support["conditional_state_fallback_types"]:
            continue
        deviations.append(float(np.linalg.norm(estimate.primary.delta - point.delta)))
        signed.append(estimate.primary.signed_contributions)
        for weight, result in estimate.reference_results.items():
            references[weight].append(result.energy)
    success = len(deviations)
    if success < max(min(20, iterations), int(np.ceil(0.8 * iterations))):
        return Uncertainty("unstable_resampling", success, iterations, None, {}, {}, tuple(map(int, seeds)))
    radius = np.quantile(deviations, level)
    norm = np.linalg.norm(point.delta)
    p = (1 + np.count_nonzero(np.asarray(deviations) >= norm)) / (success + 1)
    confidence = {
        "energy": (float(max(0, norm - radius)**2), float((norm + radius)**2)),
        "signed_contributions": {
            label: tuple(np.quantile([value[label] for value in signed], [(1 - level) / 2, (1 + level) / 2]))
            for label in point.signed_contributions
        },
    }
    ref_intervals = {
        weight: tuple(np.quantile(values, [(1 - level) / 2, (1 + level) / 2]))
        for weight, values in references.items()
        if weight not in boundary_weights
    }
    return Uncertainty("boundary_descriptive" if boundary else "interior", success, iterations, None if boundary else float(p), confidence, ref_intervals, tuple(map(int, seeds)))
