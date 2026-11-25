"""Full-map interior calibration benchmark with verified vectorized endpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from scipy.stats import binomtest

from scdecode.core import Schema
from scdecode.estimate import bootstrap, fit, resample_donors
from scdecode.summaries import DonorSummaries


SCHEMA = Schema(
    ("epithelium", "immune"), (("low", "high"), ("resting", "activated")),
    ("g1", "g2", "g3", "g4"), ((0, 1), (2, 3)), (True, True, True, True),
)
FAMILIES = np.r_[np.full(4, 1 / 6), np.full(16, 1 / 12), np.full(16, 1 / 24), np.full(8, 1 / 12)]
SCENARIOS = ("baseline_only", "equal_response")


def generate(rng, donors, scenario):
    """Draw heterogeneous complete donor summaries under either exact chart null."""
    equal = int(scenario == "equal_response")
    condition = np.array([0, 1, 0, 1])
    species = np.array([0, 0, 1, 1])
    factor = np.array([100, 135, 80, 155])
    budget = np.rint(factor[:, None, None] * np.array([0.4, 0.36, 0.3])).astype(int)
    centers = np.array([570, 590, 530]) + species[:, None] * np.array([-160, 120, -135])
    centers = centers + (equal * condition[:, None]) * np.array([85, -110, 50])
    lattice = centers[:, None] + rng.integers(-budget, budget + 1, size=(4, donors, 3))
    p, q0, q1 = np.moveaxis(lattice, -1, 0)
    counts = np.stack([p * q0, p * (1000 - q0), (1000 - p) * q1, (1000 - p) * (1000 - q1)], axis=-1)

    shape = (4, donors, 4, 4)
    heterogeneity = (factor / 100)[:, None, None, None]
    species = species[:, None, None, None]
    condition = condition[:, None, None, None]
    state = np.arange(4)[None, None, :, None]
    correlated = rng.normal(size=(4, donors, 1, 1))
    mean = 0.6 * state + 1.3 * species + .35 * equal * condition
    mean = mean + heterogeneity * (.42 * rng.normal(size=shape) + .12 * correlated)
    log_sd = -.2 + .07 * state + .17 * species - .10 * equal * condition
    log_sd = log_sd + heterogeneity * (.13 * rng.normal(size=shape) + .04 * correlated)
    dependence = .07 * state - .30 * species + .22 * equal * condition
    dependence = dependence + heterogeneity * (.18 * rng.normal(size=(4, donors, 4, 2)) + .03 * correlated)
    observations = pd.DataFrame({
        "species": np.repeat(["A", "A", "B", "B"], donors),
        "condition": np.repeat([0, 1, 0, 1], donors),
        "donor_id": np.arange(4 * donors),
    })
    summaries = DonorSummaries(
        observations, counts.reshape(-1, 4), mean.reshape(-1, 4, 4),
        log_sd.reshape(-1, 4, 4), dependence.reshape(-1, 4, 2),
    )
    statistics = np.concatenate([
        lattice / 1000, mean.reshape(4, donors, -1), log_sd.reshape(4, donors, -1),
        dependence.reshape(4, donors, -1),
    ], axis=-1)
    controls = statistics[[0, 2], :, 3:].reshape(2 * donors, -1).copy()
    controls[:, -8:] = np.tanh(controls[:, -8:])
    scales = np.r_[np.ones(4), np.maximum(controls.std(axis=0, ddof=1), 0.1)]
    return summaries, statistics, np.sqrt(FAMILIES) / scales


def embed(armpoints, weights):
    p = np.stack([armpoints[..., 0], 1 - armpoints[..., 0]], axis=-1)
    q = np.stack([armpoints[..., 1:3], 1 - armpoints[..., 1:3]], axis=-1)
    roots = np.sqrt((p[..., None] * q).reshape(*p.shape[:-1], 4))
    scaled = [roots]
    for values in (armpoints[..., 3:19], armpoints[..., 19:35], np.tanh(armpoints[..., 35:])):
        values = values.reshape(*roots.shape, -1)
        scaled.append((values * roots[..., None]).reshape(*roots.shape[:-1], -1))
    return np.concatenate(scaled, axis=-1) * weights


def endpoint(parameters, weights):
    """Endpoint contrast equivalent to the sum of all five Shapley vectors."""
    a0, a1, b0, b1 = parameters
    reference = (a0 + b0) / 2
    return embed(reference + a1 - a0, weights) - embed(reference + b1 - b0, weights)


def validate_equivalence(draws=23, donors=12, seed=1073):
    """Cross-check point, every resampled endpoint, and inference against production."""
    rng = np.random.default_rng(seed)
    for scenario in SCENARIOS:
        summaries, statistics, weights = generate(rng, donors, scenario)
        point = fit(summaries, SCHEMA, references=(0.5,), study=None)
        delta = endpoint(statistics.mean(axis=1), weights)
        assert_allclose(point.metric.weights, weights, atol=1e-10)
        assert_allclose(point.primary.delta, delta, atol=1e-10)

        actual = bootstrap(summaries, point, iterations=draws, seed=seed, study=None)
        indices = np.stack([
            np.random.default_rng(draw).integers(0, donors, size=(4, donors)) for draw in actual.seeds
        ], axis=1)
        sampled = statistics[np.arange(4)[:, None, None], indices].mean(axis=2)
        deltas = endpoint(sampled, weights)
        for row, draw in enumerate(actual.seeds):
            selection = resample_donors(summaries, np.random.default_rng(draw), study=None)
            result = fit(selection, SCHEMA, references=(0.5,), study=None, metric=point.metric)
            assert_allclose(result.primary.delta, deltas[row], atol=1e-10)
        size = np.linalg.norm(delta)
        errors = np.linalg.norm(deltas - delta, axis=-1)
        assert_allclose(actual.p_value, (1 + np.count_nonzero(errors >= size)) / (draws + 1))
        bound = np.quantile(errors, 0.95)
        assert_allclose(actual.confidence["energy"], [max(0.0, size - bound) ** 2, (size + bound) ** 2])


def rate(events, runs):
    events = int(events)
    interval = binomtest(events, runs).proportion_ci(method="wilson")
    return {"estimate": events / runs, "mc95": [float(interval.low), float(interval.high)], "events": events}


def benchmark(runs, draws, arm_sizes, seed):
    started = perf_counter()
    validate_equivalence()
    rng = np.random.default_rng(seed)
    results = {}
    for donors in arm_sizes:
        by_scenario = {}
        for scenario in SCENARIOS:
            rejected, covered, corrected_rejected, corrected_covered = 0, 0, 0, 0
            for _ in range(runs):
                _, data, weights = generate(rng, donors, scenario)
                point = endpoint(data.mean(axis=1), weights)
                selection = rng.integers(0, donors, size=(4, draws, donors))
                sampled = data[np.arange(4)[:, None, None], selection].mean(axis=2)
                resampled = endpoint(sampled, weights)
                distances = np.linalg.norm(resampled - point, axis=-1)
                corrected = np.sqrt(donors / (donors - 1)) * distances
                size = np.linalg.norm(point)
                rejected += (1 + np.count_nonzero(distances >= size)) / (draws + 1) <= 0.05
                corrected_rejected += (1 + np.count_nonzero(corrected >= size)) / (draws + 1) <= 0.05
                covered += size <= np.quantile(distances, 0.95)
                corrected_covered += size <= np.quantile(corrected, 0.95)
            by_scenario[scenario] = {
                "type_i_error": rate(rejected, runs), "coverage": rate(covered, runs),
                "size_corrected_type_i_error": rate(corrected_rejected, runs),
                "size_corrected_coverage": rate(corrected_covered, runs),
            }
        results[donors] = by_scenario
    return {
        "scenario_scope": (
            "All five donor-summary blocks; two cell types, two states per type, four genes in two bivariate "
            "modules; interior state mass, complete balanced independent donor arms, no covariates"
        ),
        "production_crosscheck": "23 individual bootstrap draws, point fit, interval and p-value per scenario",
        "null": "equal cross-species disease contrasts on all response coordinates",
        "size_correction": "sqrt(n/(n-1)) applied to centered-distance draws, exploratory equal-arm-size sensitivity",
        "seed": seed, "runs_per_scenario_and_arm_size": runs, "bootstrap_draws": draws,
        "seconds": perf_counter() - started, "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--draws", type=int, default=199)
    parser.add_argument("--arm-size", type=int, nargs="+", default=[8, 12, 24, 48])
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--output", type=Path, default=Path("results/calibration/interior_monte_carlo.json"))
    args = parser.parse_args()
    if min(args.arm_size) < 3 or args.runs < 2 or args.draws < 19:
        parser.error("need at least 3 donors per arm, 2 Monte Carlo runs and 19 resampling draws")
    report = benchmark(args.runs, args.draws, args.arm_size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(report, indent=2) + "\n"
    args.output.write_text(body)
    print(body, end="")


if __name__ == "__main__":
    main()
