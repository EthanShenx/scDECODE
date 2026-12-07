"""Oracle cell simulations and a fast, independently checkable null benchmark."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .core import Parameters, Schema, covariance_from_charts


SCENARIOS = (
    "baseline_only", "equal_response", "composition", "state", "mean", "variability",
    "dependence", "mixed", "cancellation", "shared_emergence", "unilateral_emergence",
    "rare_unequal_depth", "continuum", "confounded",
)


@dataclass(frozen=True)
class Simulation:
    matrix: np.ndarray
    obs: pd.DataFrame
    schema: Schema
    controls: dict[str, Parameters]
    cases: dict[str, Parameters]


def simulate_cells(scenario="mixed", *, donors=12, cells=220, seed=42):
    """Generate cells nested in independent units, with oracle molecular states.

    The values are continuous analysis-scale observations. Depth controls how
    many cells each unit contributes. The sample covariance is fitted separately
    within each unit by the estimator rather than treated as known.
    """
    if scenario not in SCENARIOS or donors < 2 or cells < 10:
        raise ValueError("specify a known scenario with at least two donors and ten cells")
    novelty = scenario in {"shared_emergence", "unilateral_emergence", "rare_unequal_depth", "continuum"}
    state_labels = ("basal", "activated", "emergent") if novelty else ("basal", "activated")
    schema = Schema(
        ("epithelial", "immune"),
        (state_labels, ("resting", "activated")),
        ("g1", "g2", "g3", "g4", "g5", "g6"),
        ((0, 1, 2), (3, 4, 5)),
        (True, True, False, True, True) if novelty else (True, True, True, True),
    )
    rng = np.random.default_rng(seed)
    n_states = schema.n_states
    controls, cases, matrices, metadata = {}, {}, [], []
    for sp, species in enumerate(("A", "B")):
        type_mass = np.array([0.6 - 0.16 * sp, 0.4 + 0.16 * sp])
        first = [0.66 + 0.08 * sp, 0.34 - 0.08 * sp]
        if novelty:
            rare = 0.018 if scenario in {"rare_unequal_depth", "continuum"} else 0.0
            first = [p * (1 - rare) for p in first] + [rare]
        state_mass = (np.array(first), np.array([0.65 - 0.18 * sp, 0.35 + 0.18 * sp]))
        mean = np.arange(n_states)[:, None] * np.array([[.65, .25, -.1, .9, -.5, .25]]) + 0.8 * sp
        if novelty:
            mean[2] += [4, -2, 1, 3, 0, -2]
        log_sd = np.full((n_states, len(schema.genes)), 0.12 * sp)
        dep = np.zeros((n_states, len(schema.edges)))
        dep[:, 0] = 0.35 * sp
        controls[species] = Parameters(type_mass.copy(), tuple(p.copy() for p in state_mass), mean.copy(), log_sd.copy(), dep.copy())
        f = 1.0 if sp == 0 else (1.0 if scenario == "equal_response" else -0.45)
        if scenario in {"equal_response", "composition", "mixed", "cancellation"}:
            type_mass += f * np.array([-.12, .12])
        if scenario in {"equal_response", "state", "mixed", "cancellation"}:
            state_mass[0][:2] += f * np.array([-.13, .13])
        if scenario in {"equal_response", "mean", "mixed", "cancellation", "confounded"}:
            mean[0, :2] += f * np.array([1.2, -.55])
            if scenario == "cancellation":
                mean[0, :2] += f * np.array([-1.55, .20])
        if scenario in {"equal_response", "variability", "mixed"}:
            log_sd[0, 1] += .30 * f
        if scenario in {"equal_response", "dependence", "mixed"}:
            dep[0, 0] += .6 * f
        if novelty:
            emergence = 0.16 if scenario == "shared_emergence" or (scenario == "unilateral_emergence" and sp == 0) else 0
            if scenario == "continuum":
                emergence = .055 if sp == 0 else .015
                mean[2] -= np.array([2, -1, 0, 1.5, 0, -1])
            state_mass[0][:] += np.array([-emergence, 0, emergence])
        cases[species] = Parameters(type_mass, state_mass, mean, log_sd, dep)
        for condition, arm in enumerate((controls[species], cases[species])):
            for donor in range(donors):
                depth = max(18, cells // 5) if scenario == "rare_unequal_depth" and sp == 1 else cells
                depth = int(rng.uniform(0.75, 1.25) * depth)
                prob = np.concatenate([p * q for p, q in zip(arm.type_mass, arm.state_mass)])
                state_draws = rng.multinomial(depth, prob)
                age = float(rng.normal(44 + 4 * condition, 6))
                sex = "F" if donor % 2 == 0 else "M"
                study = f"{species}-{condition}" if scenario == "confounded" else f"{species}-study"
                donor_effect = rng.normal(0, .18, len(schema.genes))
                donor_effect += 0.009 * (age - 44)
                for state, count in enumerate(state_draws):
                    if not count:
                        continue
                    covariance = covariance_from_charts(arm.log_sd[state], arm.dependence[state], schema.modules)
                    measurement = rng.multivariate_normal(arm.mean[state] + donor_effect, covariance, count)
                    matrices.append(measurement)
                    kind, label = schema.flat_states[state]
                    metadata.extend([(species, condition, f"{species}-{condition}-{donor}", study, age, sex, kind, label)] * count)
    obs = pd.DataFrame(metadata, columns=["species", "condition", "donor_id", "study", "age", "sex", "cell_type", "state"])
    return Simulation(np.vstack(matrices), obs, schema, controls, cases)


def fit_simulated_population(simulation, seed):
    """Observe the simulated log abundances through a fixed multinomial UMI assay.

    The scenario names describe interventions on the continuous generating
    parameters. The fixed-depth assay measures relative counts given a
    constant reference log-abundance. An equal additive response on the log
    scale can therefore give different measured responses across baselines.
    All generated cells supply 32 panel-plus-reference UMIs. The fit uses
    all cells for occupancy and a molecular draw depth of three.
    """
    from anndata import AnnData
    from scipy.special import softmax
    from .population_inputs import run_population_anndata

    schema = simulation.schema
    genes = [*schema.genes, "reference"]
    rates = softmax(np.column_stack((simulation.matrix, np.zeros(len(simulation.obs)))), axis=1)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    counts = rng.multinomial(32, rates)
    datasets = []
    species = tuple(simulation.controls)
    for name in species:
        rows = simulation.obs.species == name
        obs = simulation.obs.loc[rows].copy()
        obs.index = obs.index.map(str)
        datasets.append(AnnData(counts[rows], obs=obs, var=pd.DataFrame(index=genes)))
    registry = pd.DataFrame({key: genes for key in ("ortholog_id", *species)})
    return run_population_anndata(*datasets, registry, species=species, molecular_genes=schema.genes,
                                  normalization_genes=["reference"], state_levels=dict(zip(schema.types, schema.states)),
                                  seed=seed)


def _wilson(successes, n):
    ci = binomtest(successes, n).proportion_ci(method="wilson")
    return {"estimate": successes / n, "mc95": [float(ci.low), float(ci.high)], "events": successes}


def null_benchmark(*, runs=500, draws=199, donors=12, seed=873):
    """Evaluate centered donor bootstrap in its mean-only interior special case.

    Algebraically, with fixed unit occupancy and identity feature scaling, the
    complete 32-hybrid vector reduces to the standardized four-arm mean
    contrast. The batch implementation avoids enumerating identical hybrids.
    """
    if min(runs, draws, donors) < 2:
        raise ValueError("simulation requires at least two runs, draws, and donors")
    rng = np.random.default_rng(seed)
    started = perf_counter()
    result = {}
    signs = np.array([-1, 1, 1, -1])[:, None]
    for name, change in (("baseline_only", 0.0), ("equal_response", 1.5)):
        detected = covered = 0
        for _ in range(runs):
            levels = np.array([0, change, 5, 5 + change])[:, None, None]
            units = rng.normal(size=(4, donors, 4)) * np.array([1, 1.3, .7, 1.5])[:, None, None] + levels
            observed = (units.mean(axis=1) * signs).sum(axis=0)
            indices = rng.integers(0, donors, size=(4, draws, donors))
            resampled = units[np.arange(4)[:, None, None], indices].mean(axis=2)
            bootstrap = (resampled * signs[:, None]).sum(axis=0)
            errors = np.linalg.norm(bootstrap - observed, axis=1)
            size = np.linalg.norm(observed)
            p = (1 + np.count_nonzero(errors >= size)) / (draws + 1)
            detected += int(p <= .05)
            covered += int(size <= np.quantile(errors, .95))
        result[name] = {"type_i_error": _wilson(detected, runs), "coverage": _wilson(covered, runs)}
    return {
        "scenario_scope": "Gaussian donor mean contrasts, fixed occupancy and metric, heterogeneous arm variance",
        "seed": seed, "runs_per_scenario": runs, "bootstrap_draws": draws, "donors_per_arm": donors,
        "seconds": perf_counter() - started, "results": result,
    }
