"""Reusable estimation steps for cross-species disease response comparisons."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
import pandas as pd

from .core import (
    Metric, Parameters, Schema, _check_parameters, _decompose_transported,
    difference, reference, transport_response,
)
from .estimate import Fit, _parameters, _training_controls, bootstrap

DEFAULT_REFERENCES = (0.0, 0.25, 0.5, 0.75, 1.0)
_DEFAULT_STUDY = object()


@dataclass(frozen=True)
class ConditionProfiles:
    """Adjusted arm profiles and the design needed to use or resample them."""

    schema: Schema
    species: tuple[str, str]
    controls: dict
    cases: dict
    support: dict
    covariates: tuple[str, ...]
    study: str | None
    min_donors: int
    fixed_controls: dict | None = None
    transport: str = "absolute"
    reference_weights: tuple = DEFAULT_REFERENCES
    comparison: str | None = None
    donor_fingerprint: str | None = None

    @property
    def reference_controls(self):
        return self.controls if self.fixed_controls is None else self.fixed_controls


@dataclass(frozen=True)
class DiseaseResponses:
    profiles: ConditionProfiles
    by_species: dict[str, Parameters]
    transport: str


@dataclass(frozen=True)
class SharedControlReference:
    profiles: ConditionProfiles
    weight: float
    parameters: Parameters


@dataclass(frozen=True)
class TransportedResponses:
    responses: DiseaseResponses
    reference: SharedControlReference
    by_species: dict[str, Parameters]
    projection_changes: dict


@dataclass(frozen=True)
class StepwiseDecomposition:
    """Fitted comparison with a selected reference for inspection and plotting."""

    fit: Fit
    weight: float
    reference_weights: tuple = DEFAULT_REFERENCES
    comparison: str | None = None
    donor_fingerprint: str | None = None

    @property
    def decomposition(self):
        return self.fit.reference_results[self.weight]


def _estimate_profiles(summaries, schema, species, covariates, study, min_donors, *,
                       frozen=False, fixed_controls=None, transport="absolute",
                       references=DEFAULT_REFERENCES, comparison=None):
    labels = tuple(summaries.obs["species"].unique()) if species is None else tuple(species)
    if len(labels) != 2 or set(labels) != set(summaries.obs["species"]):
        raise ValueError("the contrast requires exactly two species")
    schema, controls, cases, support = _parameters(
        summaries, schema, labels, covariates, study, min_donors, frozen=frozen,
    )
    return ConditionProfiles(schema, labels, controls, cases, support, tuple(covariates), study,
                             min_donors, fixed_controls, transport, tuple(references), comparison)


def estimate_adjusted_condition_profiles(donors, *, covariates=None, study=_DEFAULT_STUDY, min_donors=None):
    """Estimate control and disease profiles; a discovery split freezes support and reference controls.

    Adjustment can be changed using covariates recorded in the donor summaries.
    Pass study=None to explicitly disable study adjustment.
    """
    if min_donors is not None and min_donors < 2:
        raise ValueError("At least two biological units per arm are required")
    options = donors.fit_options
    common = dict(species=donors.species,
                  covariates=donors.covariates if covariates is None else tuple(covariates),
                  study=donors.study if study is _DEFAULT_STUDY else study,
                  min_donors=donors.min_donors if min_donors is None else min_donors,
                  transport=options.get("transport", "absolute"),
                  references=options.get("references", DEFAULT_REFERENCES),
                  comparison=donors.comparison)
    schema = donors.schema
    fixed_controls = options.get("fixed_controls")
    frozen = options.get("frozen", False) or options.get("metric") is not None
    if donors.discovery_summaries is not None:
        if {"metric", "fixed_controls", "frozen"} & options.keys():
            raise ValueError("A discovery split determines its frozen metric without overrides")
        discovery = _estimate_profiles(donors.discovery_summaries, schema, **common)
        schema, fixed_controls, frozen = discovery.schema, discovery.controls, True
    profiles = _estimate_profiles(donors.summaries, schema, **common, frozen=frozen, fixed_controls=fixed_controls)
    return replace(profiles, donor_fingerprint=_donor_fingerprint(donors))


def _control_metric(summaries, profiles, controls, options):
    training = _training_controls(summaries, profiles.species, profiles.schema, controls)
    return Metric.from_controls(profiles.schema, training, **options)


def _donor_fingerprint(donors):
    """Identify the estimation and discovery summaries used by the public stages."""
    digest = sha256()
    for sample in (donors.summaries, donors.discovery_summaries):
        if sample is None:
            continue
        digest.update(repr(tuple(sample.obs.columns)).encode())
        rows = pd.util.hash_pandas_object(sample.obs, index=False).to_numpy()
        for values in (rows, sample.counts, sample.mean, sample.log_sd, sample.dependence):
            array = np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<"))
            digest.update(repr((array.shape, array.dtype.str)).encode())
            digest.update(array.ravel().view(np.uint8))
    return digest.hexdigest()


def _check_donor_inputs(donors, fitted, fingerprint=None):
    # Support can shrink after fitting. Every physical axis must retain its original order.
    axes = ("types", "states", "genes", "modules")
    if donors.species != fitted.species or any(getattr(donors.schema, axis) != getattr(fitted.schema, axis)
                                              for axis in axes):
        raise ValueError("Donor summaries must use the same ordered species, cell types, states, genes and modules.")
    if fingerprint is not None and _donor_fingerprint(donors) != fingerprint:
        raise ValueError("Use the donor summaries used to fit this comparison.")


def fit_control_metric(donors, profiles, **metric_options):
    """Scale metric coordinates on discovery controls, or estimation controls for an unsplit analysis."""
    _check_donor_inputs(donors, profiles, profiles.donor_fingerprint)
    if donors.discovery_summaries is not None and profiles.fixed_controls is None:
        raise ValueError("Use profiles estimated with the same discovery split as the donor summaries.")
    if donors.fit_options.get("metric") is not None:
        metric = donors.fit_options["metric"]
        if metric_options or profiles.schema != metric.schema:
            raise ValueError("A supplied frozen metric must match the schema and cannot be rescaled.")
        return metric
    options = {**(donors.fit_options.get("metric_options") or {}), **metric_options}
    if donors.discovery_summaries is not None:
        return _control_metric(donors.discovery_summaries, profiles, profiles.fixed_controls, options)
    return _control_metric(donors.summaries, profiles, profiles.controls, options)


def compute_species_disease_responses(profiles, *, transport=None):
    """Subtract the adjusted control profile from disease within each ordered species."""
    method = profiles.transport if transport is None else transport
    changes = {s: difference(profiles.cases[s], profiles.controls[s], transport=method)
               for s in profiles.species}
    return DiseaseResponses(profiles, changes, method)


def build_shared_control_reference(profiles, weight=0.5):
    """Mix the two reference controls, giving weight to the first species."""
    controls = profiles.reference_controls
    parameters = reference(*(controls[s] for s in profiles.species), weight=weight)
    _check_parameters(profiles.schema, parameters, probability=True)
    return SharedControlReference(profiles, weight, parameters)


def transport_disease_responses(responses, reference):
    """Apply both within-species changes to one reference and retain projection diagnostics."""
    profiles = responses.profiles
    if profiles is not reference.profiles:
        raise ValueError("Build the shared control reference from the same condition profiles as the responses.")
    transported, diagnostics = {}, {}
    for species in profiles.species:
        change = responses.by_species[species]
        _check_parameters(profiles.schema, change, probability=False)
        value, projection = transport_response(reference.parameters, change, transport=responses.transport)
        _check_parameters(profiles.schema, value, probability=True)
        transported[species], diagnostics[species] = value, projection
    return TransportedResponses(responses, reference, transported, diagnostics)


def _assemble_fit(profiles, metric, transport, results):
    return Fit(profiles.schema, metric, profiles.species, profiles.controls, profiles.cases,
               profiles.support, results, transport, profiles.fixed_controls, profiles.covariates,
               profiles.study, profiles.min_donors)


def decompose_response_discordance(transported, metric):
    """Compute total energy, five signed contributions and interactions for one reference."""
    responses = transported.responses
    profiles = responses.profiles
    result = _decompose_transported(
        profiles.schema, metric, *(transported.by_species[s] for s in profiles.species),
        tuple(transported.projection_changes[s] for s in profiles.species),
    )
    weight = transported.reference.weight
    fit = _assemble_fit(profiles, metric, responses.transport, {weight: result})
    return StepwiseDecomposition(fit, weight, profiles.reference_weights, profiles.comparison, profiles.donor_fingerprint)


def evaluate_reference_sensitivity(comparison, metric=None, *, weights=None):
    """Evaluate requested reference weights from species responses or a previously fitted comparison.

    The returned comparison contains the selected weights in fit.reference_results.
    Existing results are reused when a fitted comparison is supplied.
    """
    cached = {}
    if isinstance(comparison, StepwiseDecomposition):
        if metric is not None:
            raise ValueError("A fitted comparison already has a frozen metric.")
        fit = comparison.fit
        metric = fit.metric
        cached = fit.reference_results
        profiles = ConditionProfiles(fit.schema, fit.species, fit.controls, fit.cases, fit.support,
                                     fit.covariates, fit.study, fit.min_donors, fit.fixed_controls,
                                     fit.transport, comparison.reference_weights, comparison.comparison, comparison.donor_fingerprint)
        responses = compute_species_disease_responses(profiles)
    elif isinstance(comparison, DiseaseResponses) and metric is not None:
        profiles, responses = comparison.profiles, comparison
    else:
        raise TypeError("Supply a fitted comparison, or species disease responses and a metric.")
    weights = tuple(profiles.reference_weights if weights is None else weights)
    if not weights:
        raise ValueError("Choose at least one reference weight.")
    results = {}
    for weight in dict.fromkeys(weights):
        if weight in cached:
            results[weight] = cached[weight]
        else:
            baseline = build_shared_control_reference(profiles, weight)
            transported = transport_disease_responses(responses, baseline)
            results[weight] = decompose_response_discordance(transported, metric).decomposition
    fit = _assemble_fit(profiles, metric, responses.transport, results)
    return StepwiseDecomposition(fit, 0.5 if 0.5 in results else weights[0], weights, profiles.comparison, profiles.donor_fingerprint)


def bootstrap_donor_uncertainty(donors, comparison, *, iterations=None, seed=None, **options):
    """Run donor-cluster inference using the saved fit and the estimation donors."""
    fitted = comparison.fit if isinstance(comparison, StepwiseDecomposition) else comparison
    _check_donor_inputs(donors, fitted, getattr(comparison, "donor_fingerprint", None))
    if 0.5 not in fitted.reference_results:
        raise ValueError("Include the balanced reference (weight=0.5) before running inference.")
    return bootstrap(donors.summaries, fitted, iterations=donors.bootstrap_draws if iterations is None else iterations,
                     seed=donors.bootstrap_seed if seed is None else seed, **options)
