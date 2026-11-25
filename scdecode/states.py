"""Frozen, lineage-specific state dictionaries and replicate-level occupancy."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class _Prototype:
    center: np.ndarray
    radius: float
    donor_centers: np.ndarray
    label: str = ""
    status: str = ""


@dataclass(frozen=True)
class _Lineage:
    center: np.ndarray
    scale: np.ndarray
    healthy: tuple[tuple[_Prototype, ...], tuple[_Prototype, ...]]
    novel: tuple[tuple[_Prototype, ...], tuple[_Prototype, ...]]
    novelty_radii: tuple[float, float]


@dataclass(frozen=True)
class StateAssignment:
    labels: np.ndarray
    status: np.ndarray
    labels_by_type: Mapping[str, tuple[str, ...]]
    species_names: tuple[str, str]


def _label(lineage: str, kind: str, suffix: str = "") -> str:
    return f"{quote(lineage, safe='')}::{kind}" + (f"::{suffix}" if suffix else "")


@dataclass(frozen=True)
class StateDictionary:
    """State template mappings fixed on discovery donors and reusable as-is."""

    species_names: tuple[str, str]
    feature_count: int
    labels_by_type: Mapping[str, tuple[str, ...]]
    lineages: Mapping[str, _Lineage]

    @property
    def status_by_label(self) -> dict[str, str]:
        """Return the discovery status of every label, including absent labels."""
        status = {_label(lineage, "unresolved"): "unresolved" for lineage in self.labels_by_type}
        for template in self.lineages.values():
            status.update({p.label: p.status for block in (*template.healthy, *template.novel)
                           for p in block})
        return status

    def transform(
        self, features: np.ndarray, *, species: np.ndarray, cell_type: np.ndarray
    ) -> StateAssignment:
        values = _feature_matrix(features)
        if values.shape[1] != self.feature_count:
            raise ValueError("Anchor feature width differs from the fitted dictionary")
        species = _vector(species, values.shape[0], "species")
        cell_type = _vector(cell_type, values.shape[0], "cell_type")
        if not set(species).issubset(self.species_names):
            raise ValueError("Input contains a species absent from the fitted dictionary")
        labels_by_type = dict(self.labels_by_type)
        labels = np.empty(len(values), dtype=object)
        status = np.full(len(values), "unresolved", dtype=object)
        for lineage in np.unique(cell_type):
            type_rows = cell_type == lineage
            unresolved = _label(lineage, "unresolved")
            labels[type_rows] = unresolved
            labels_by_type.setdefault(lineage, (unresolved,))
            template = self.lineages.get(lineage)
            if template is None:
                continue
            # Every prototype is queried in every arm, including when training
            # found support in one species only. A missing match cannot force
            # observed occupancy in the other species to zero.
            rows = np.flatnonzero(type_rows)
            normalized = (values[rows] - template.center) / template.scale
            healthy_centers, novelty_limits = _reference_envelope(
                template.healthy, template.novelty_radii
            )
            clear = _outside_reference(normalized, healthy_centers, novelty_limits)
            for eligible, families in ((~clear, template.healthy), (clear, template.novel)):
                prototypes = [p for block in families for p in block]
                if not prototypes or not eligible.any():
                    continue
                distances = cdist(normalized[eligible], [p.center for p in prototypes])
                radii = np.array([p.radius for p in prototypes])
                distances[distances > radii] = np.inf
                closest = distances.argmin(axis=1)
                accepted = np.isfinite(distances[np.arange(len(closest)), closest])
                chosen = [prototypes[p] for p in closest[accepted]]
                labels[rows[eligible][accepted]] = [p.label for p in chosen]
                status[rows[eligible][accepted]] = [p.status for p in chosen]
        return StateAssignment(labels, status, labels_by_type, self.species_names)


def _feature_matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError("Anchor features must be a finite two-dimensional matrix")
    return values


def _vector(values: np.ndarray, n_rows: int, name: str) -> np.ndarray:
    result = np.asarray(values)
    if result.shape != (n_rows,) or pd.isna(result).any():
        raise ValueError(f"{name} must provide one nonmissing label per cell")
    result = result.astype(str)
    if np.any(np.char.str_len(np.char.strip(result)) == 0):
        raise ValueError(f"{name} labels may not be blank")
    return result


def _conditions(values: np.ndarray, n_rows: int) -> np.ndarray:
    result = np.asarray(values)
    if result.shape != (n_rows,) or pd.isna(result).any() or not np.isin(result, [0, 1]).all():
        raise ValueError("condition must contain one control (0) or disease (1) label per cell")
    return result.astype(bool)


def _weights(donors: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(donors, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def _quantile(values: np.ndarray, donors: np.ndarray, quantile: float) -> float:
    order = np.argsort(values, kind="stable")
    weights = _weights(donors)[order]
    index = np.searchsorted(np.cumsum(weights), quantile * weights.sum())
    return float(values[order[min(index, len(order) - 1)]])


def _nearest(values: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = cdist(values, centers)
    indices = distances.argmin(axis=1)
    return indices, distances[np.arange(len(values)), indices]


def _centers(values: np.ndarray, donors: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    n_clusters = min(n_clusters, len(np.unique(values, axis=0)))
    weights = _weights(donors)
    if n_clusters == 1:
        return np.average(values, weights=weights, axis=0)[None, :]
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=n_clusters, n_init=3, random_state=seed).fit(
            values, sample_weight=weights
        ).cluster_centers_


def _donor_centers(values: np.ndarray, donors: np.ndarray) -> np.ndarray:
    return np.stack([values[donors == unit].mean(axis=0) for unit in np.unique(donors)])


def _healthy(
    values: np.ndarray,
    donors: np.ndarray,
    n_clusters: int,
    quantile: float,
    novelty_quantile: float,
    min_donors: int,
    seed: int,
) -> tuple[tuple[_Prototype, ...], float, float]:
    units = np.unique(donors)
    if len(units) < min_donors:
        return (), 0.0, 0.0
    held_out_distances = np.empty(len(values))
    rng = np.random.default_rng(seed)
    for fold in np.array_split(rng.permutation(units), min(3, len(units))):
        held_out = np.isin(donors, fold)
        fitted = _centers(values[~held_out], donors[~held_out], n_clusters, seed)
        _, held_out_distances[held_out] = _nearest(values[held_out], fitted)
    radius = max(np.sqrt(np.finfo(float).eps), _quantile(held_out_distances, donors, quantile))
    novelty_radius = max(radius, _quantile(held_out_distances, donors, novelty_quantile))
    fitted = _centers(values, donors, n_clusters, seed)
    labels, _ = _nearest(values, fitted)
    prototypes = []
    for index, center in enumerate(fitted):
        rows = labels == index
        if len(np.unique(donors[rows])) >= min_donors:
            prototypes.append(_Prototype(center, radius, _donor_centers(values[rows], donors[rows])))
    return tuple(prototypes), radius, novelty_radius


def _reference_envelope(healthy, novelty_radii):
    centers = [p.center for block in healthy for p in block]
    radii = np.repeat(novelty_radii, [len(block) for block in healthy])
    return centers, radii


def _outside_reference(values, centers, radii):
    if not centers:
        return np.zeros(len(values), dtype=bool)
    return np.all(cdist(values, centers) > radii, axis=1)


def _novel(
    values: np.ndarray,
    donors: np.ndarray,
    disease: np.ndarray,
    outside_healthy_reference: np.ndarray,
    n_clusters: int,
    quantile: float,
    min_donors: int,
    min_excess: float,
    seed: int,
) -> tuple[_Prototype, ...]:
    candidates = disease & outside_healthy_reference
    if n_clusters == 0 or len(np.unique(donors[candidates])) < min_donors:
        return ()
    candidate_values, candidate_donors = values[candidates], donors[candidates]
    fitted = _centers(candidate_values, candidate_donors, n_clusters, seed)
    labels, distances = _nearest(candidate_values, fitted)
    controls = ~disease
    case_weights = _weights(donors[disease])
    control_weights = _weights(donors[controls])
    prototypes = []
    for index, center in enumerate(fitted):
        rows = labels == index
        if len(np.unique(candidate_donors[rows])) < min_donors:
            continue
        radius = max(
            np.sqrt(np.finfo(float).eps),
            _quantile(distances[rows], candidate_donors[rows], quantile)
        )
        in_region = outside_healthy_reference & (np.linalg.norm(values - center, axis=1) <= radius)
        recurrent = np.unique(donors[in_region & disease])
        case_mass = np.average(in_region[disease], weights=case_weights)
        control_mass = np.average(in_region[controls], weights=control_weights)
        if len(recurrent) >= min_donors and case_mass - control_mass >= min_excess:
            prototypes.append(_Prototype(
                center, radius, _donor_centers(candidate_values[rows], candidate_donors[rows])
            ))
    return tuple(prototypes)


def _matched_labels(
    prototypes: tuple[tuple[_Prototype, ...], tuple[_Prototype, ...]],
    lineage: str,
    kind: str,
    threshold: float,
    ambiguity_ratio: float,
    min_donors: int,
) -> tuple[tuple[_Prototype, ...], tuple[_Prototype, ...]]:
    first, second = prototypes
    pairs = {}
    if first and second:
        distances = cdist([p.center for p in first], [p.center for p in second])
        for i, j in enumerate(distances.argmin(axis=1)):
            distance = distances[i, j]
            if distances[:, j].argmin() != i or distance > threshold:
                continue
            row_runner_up = np.delete(distances[i], j).min(initial=np.inf)
            col_runner_up = np.delete(distances[:, j], i).min(initial=np.inf)
            if distance >= ambiguity_ratio * min(row_runner_up, col_runner_up):
                continue
            first_support = np.linalg.norm(first[i].donor_centers - second[j].center, axis=1)
            second_support = np.linalg.norm(second[j].donor_centers - first[i].center, axis=1)
            if min(np.count_nonzero(first_support <= threshold),
                   np.count_nonzero(second_support <= threshold)) >= min_donors:
                pairs[(0, i)] = pairs[(1, j)] = _label(lineage, f"{kind}_shared", str(i))
    results = []
    for species_index, candidates in enumerate(prototypes):
        labelled = []
        for index, template in enumerate(candidates):
            shared = pairs.get((species_index, index))
            label = shared or _label(lineage, f"{kind}_unmatched", f"{species_index}.{index}")
            status = f"{kind}_{'matched' if shared else 'unmatched'}"
            labelled.append(_Prototype(
                template.center, template.radius, template.donor_centers, label, status
            ))
        results.append(tuple(labelled))
    return results[0], results[1]


def fit_state_dictionary(
    features: np.ndarray,
    *,
    species: np.ndarray,
    condition: np.ndarray,
    donor: np.ndarray,
    cell_type: np.ndarray,
    healthy_prototypes: int = 2,
    novel_prototypes: int = 2,
    min_donors: int = 2,
    max_cells_per_stratum: int = 256,
    support_quantile: float = 0.975,
    novelty_quantile: float | None = None,
    min_novel_excess: float = 0.01,
    match_scale: float = 1.5,
    ambiguity_ratio: float = 0.8,
    seed: int = 0,
) -> StateDictionary:
    """Fit an ortholog anchor-panel dictionary on discovery cells only.

    Healthy controls define common scaling and species-specific radii calibrated
    by held-out discovery donors. Novel templates clear both healthy envelopes
    at the larger of 0.99 and the support quantile by default. They must also
    recur across disease donors and exceed discovery control occupancy.
    Cells between the envelopes remain unresolved. These empirical discovery
    filters are separate from held-out occupancy estimation.
    """
    values = _feature_matrix(features)
    n_rows = len(values)
    species = _vector(species, n_rows, "species")
    donor = _vector(donor, n_rows, "donor")
    cell_type = _vector(cell_type, n_rows, "cell_type")
    disease = _conditions(condition, n_rows)
    species_names = tuple(np.unique(species).tolist())
    if len(species_names) != 2:
        raise ValueError("State fitting requires exactly two species")
    if min_donors < 2 or healthy_prototypes < 1 or novel_prototypes < 0 or max_cells_per_stratum < 1:
        raise ValueError("Invalid prototype counts, donor minimum or cell cap")
    novelty_quantile = max(0.99, support_quantile) if novelty_quantile is None else novelty_quantile
    if not 0 < support_quantile < 1 or not support_quantile <= novelty_quantile <= 1 or not (
        0 < min_novel_excess <= 1
    ):
        raise ValueError("Novelty requires ordered support quantiles and a positive occupancy excess")
    if not 0 < ambiguity_ratio < 1 or not np.isfinite(
        match_scale
    ) or match_scale <= 0:
        raise ValueError("Invalid support quantile, match scale or ambiguity ratio")

    rng = np.random.default_rng(seed)
    lineages = {}
    labels_by_type = {}
    for lineage in np.unique(cell_type):
        unresolved = _label(lineage, "unresolved")
        labels_by_type[lineage] = (unresolved,)
        groups = []
        for name in species_names:
            selected = np.flatnonzero((cell_type == lineage) & (species == name))
            strata = []
            for unit, is_disease in product(np.unique(donor[selected]), (False, True)):
                rows = selected[(donor[selected] == unit) & (disease[selected] == is_disease)]
                if len(rows) > max_cells_per_stratum:
                    rows = np.sort(rng.choice(rows, size=max_cells_per_stratum, replace=False))
                strata.append(rows)
            groups.append(np.concatenate(strata) if strata else selected)
        controls = [rows[~disease[rows]] for rows in groups]
        if not any(len(rows) for rows in controls):
            continue
        nonempty = [rows for rows in controls if len(rows)]
        weights = [_weights(donor[rows]) for rows in nonempty]
        weights = np.concatenate([weight / weight.sum() for weight in weights])
        baseline = values[np.concatenate(nonempty)]
        baseline_offset = baseline - baseline[0]
        amplitude = np.max(np.abs(baseline_offset), axis=0)
        divisor = np.where(amplitude > 0, amplitude, 1.0)
        scaled = baseline_offset / divisor
        relative_center = np.average(scaled, axis=0, weights=weights)
        center = baseline[0] + divisor * relative_center
        scale = divisor * np.sqrt(np.average((scaled - relative_center) ** 2, axis=0, weights=weights))
        unscaled = scale == 0
        if unscaled.any():
            # A constant control axis has no scale. Use discovery spread on
            # those axes only, retaining measurable departure from controls.
            observed = values[np.concatenate(groups)][:, unscaled]
            discovery_span = np.max(np.abs(observed - center[unscaled]), axis=0)
            scale[unscaled] = np.where(discovery_span > 0, discovery_span, 1.0)
        healthy_a, radius_a, clearance_a = _healthy(
            (values[controls[0]] - center) / scale, donor[controls[0]], healthy_prototypes,
            support_quantile, novelty_quantile, min_donors, seed
        )
        healthy_b, radius_b, clearance_b = _healthy(
            (values[controls[1]] - center) / scale, donor[controls[1]], healthy_prototypes,
            support_quantile, novelty_quantile, min_donors, seed
        )
        healthy = (healthy_a, healthy_b)
        novelty_radii = (clearance_a, clearance_b)
        reference_centers, reference_radii = _reference_envelope(healthy, novelty_radii)
        novel = []
        for rows, prototypes in zip(groups, healthy):
            normalized = (values[rows] - center) / scale
            candidates = _novel(
                normalized, donor[rows], disease[rows],
                _outside_reference(normalized, reference_centers, reference_radii),
                novel_prototypes, support_quantile, min_donors, min_novel_excess, seed
            ) if prototypes else ()
            novel.append(candidates)
        threshold = match_scale * np.hypot(radius_a, radius_b)
        healthy = _matched_labels(
            healthy, lineage, "healthy", threshold, ambiguity_ratio, min_donors
        )
        novel = _matched_labels(
            (novel[0], novel[1]), lineage, "novel", threshold, ambiguity_ratio, min_donors
        )
        lineages[lineage] = _Lineage(center, scale, healthy, novel, novelty_radii)
        labels = {p.label for block in (*healthy, *novel) for p in block}
        labels_by_type[lineage] = tuple(sorted(labels | {unresolved}))
    return StateDictionary(species_names, values.shape[1], labels_by_type, lineages)


def _occupancy_bounds(fractions: np.ndarray, alpha: float) -> tuple[float, float]:
    """Bounds for independent bounded donor-level fractions."""
    n_units = len(fractions)
    if not n_units:
        return np.nan, np.nan
    mean = float(fractions.mean())
    if mean == 0:
        return 0.0, float(-np.expm1(np.log(alpha) / n_units))
    if mean == 1:
        return float(np.exp(np.log(alpha) / n_units)), 1.0
    radius = np.sqrt(np.log(1.0 / alpha) / (2.0 * n_units))
    return max(0.0, mean - radius), min(1.0, mean + radius)


def state_occupancy(
    assignment: StateAssignment,
    *,
    species: np.ndarray,
    condition: np.ndarray,
    donor: np.ndarray,
    cell_type: np.ndarray,
    min_parent_cells: int = 1,
    confidence: float = 0.95,
    practical_threshold: float = 0.01,
) -> pd.DataFrame:
    """Summarize captured state occupancy conditional on the parent lineage.

    Bounds are Bonferroni simultaneous over all displayed arms and candidates.
    Donors without enough captured parent cells are outside this estimand.
    A reproducible geometric match does not by itself imply disease emergence.
    """
    n_rows = len(assignment.labels)
    species = _vector(species, n_rows, "species")
    donor = _vector(donor, n_rows, "donor")
    cell_type = _vector(cell_type, n_rows, "cell_type")
    disease = _conditions(condition, n_rows)
    if min_parent_cells < 1 or not 0 < confidence < 1 or not 0 < practical_threshold < 1:
        raise ValueError("Invalid occupancy cell threshold, confidence or practical threshold")
    if not set(species).issubset(assignment.species_names):
        raise ValueError("Occupancy species do not match the fitted dictionary")
    labels_by_type = assignment.labels_by_type
    n_labels = sum(map(len, labels_by_type.values()))
    alpha = (1.0 - confidence) / (8 * max(n_labels, 1))
    counts = pd.DataFrame({
        "species": species, "condition": disease.astype(int), "cell_type": cell_type,
        "donor": donor, "state": assignment.labels,
    }).groupby(["species", "condition", "cell_type", "donor", "state"]).size()
    output = []
    for name, condition_id, lineage in product(assignment.species_names, (0, 1), labels_by_type):
        arm = counts.get((name, condition_id, lineage))
        if arm is None:
            arm = pd.DataFrame()
        else:
            arm = arm.unstack("state", fill_value=0)
        total = arm.sum(axis=1)
        eligible = total >= min_parent_cells
        for label in labels_by_type[lineage]:
            numerator = arm.get(label, pd.Series(0, index=arm.index, dtype=int))
            fractions = (numerator[eligible] / total[eligible]).to_numpy()
            lower, upper = _occupancy_bounds(fractions, alpha)
            output.append({
                "species": name, "condition": condition_id, "cell_type": lineage, "state": label,
                "parent_donors": len(total), "donors": len(fractions),
                "detecting_donors": np.count_nonzero(fractions), "cells": int(total[eligible].sum()),
                "occupancy": float(fractions.mean()) if len(fractions) else np.nan,
                "lower": lower, "upper": upper, "low_occupancy": upper < practical_threshold,
            })
    result = pd.DataFrame(output)
    if result.empty:
        return result
    keys = ["species", "cell_type", "state"]
    controls = result.loc[result.condition == 0, keys + ["lower", "upper"]].rename(
        columns={"lower": "control_lower", "upper": "control_upper"}
    )
    result = result.merge(controls, on=keys, how="left", validate="many_to_one")
    test = result.condition == 1
    result["response_lower"] = (result["lower"] - result["control_upper"]).where(test)
    result["response_upper"] = (result["upper"] - result["control_lower"]).where(test)
    result["disease_enriched"] = result["response_lower"] > practical_threshold
    return result.drop(columns=["control_lower", "control_upper"])
