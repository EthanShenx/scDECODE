"""Cell-level simulation, state matching, and held-out gene-panel experiments."""

import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scdecode.cli import write_json
from scdecode.core import Schema, SOURCES, correlation_to_gft, decompose, difference, gft_to_correlation, reference
from scdecode.estimate import fit, resample_donors, UnsupportedDesign
from experiments.panel_selection import panel_stability, solve_panel
from scdecode.panels import direct_attribution, evaluate_panel
from scdecode.reporters import evaluate_reporter_panel, split_aliquots
from scdecode.simulate import SCENARIOS, simulate_cells, null_benchmark
from scdecode.states import fit_state_dictionary, state_occupancy
from scdecode.summaries import summarize


def _energy_record(result):
    return {"energy": result.energy, "signed": result.signed_contributions, "sources": result.component_energies}


def _oracle(fitted, simulation):
    a, b = fitted.species
    ref = reference(simulation.controls[a], simulation.controls[b])
    return decompose(fitted.schema, fitted.metric, ref,
                     difference(simulation.cases[a], simulation.controls[a]),
                     difference(simulation.cases[b], simulation.controls[b]))


def cell_benchmark(repeats, seed):
    rng = np.random.default_rng(seed)
    records = {}
    for scenario in SCENARIOS:
        scores, skipped = [], []
        for repeat in range(repeats):
            draw = int(rng.integers(2**32))
            s = simulate_cells(scenario, donors=18, cells=280, seed=draw)
            summary = summarize(s.matrix, s.obs, s.schema, covariates=("study", "age", "sex"))
            try:
                estimate = fit(summary, s.schema, covariates=("age", "sex"), references=(.5,))
            except UnsupportedDesign as error:
                skipped.append(str(error))
                continue
            oracle = _oracle(estimate, s)
            estimation = estimate.primary
            source_error = {name: float(np.linalg.norm(estimation.source_vectors[name] - oracle.source_vectors[name]))
                            for name in SOURCES}
            identifiable_sign = {name: float(np.sign(estimation.signed_contributions[name]) == np.sign(value))
                                 for name, value in oracle.signed_contributions.items() if abs(value) > 1e-8}
            active = max(oracle.component_energies, key=oracle.component_energies.get)
            scores.append({"seed": draw, "energy": estimation.energy, "oracle_energy": oracle.energy,
                           "active_source_recovered": max(estimation.component_energies, key=estimation.component_energies.get) == active
                           if oracle.component_energies[active] > 1e-8 else None,
                           "estimated_component_energies": estimation.component_energies, "source_vector_error": source_error,
                           "sign_agreement": identifiable_sign, "supported_state_count": sum(estimate.schema.supported)})
        records[scenario] = {"replicates": repeats, "unsupported": skipped, "runs": scores}
    return records


def state_benchmark(seed):
    rng = np.random.default_rng(seed)
    output = {}
    for scenario in ("shared_emergence", "unilateral_emergence", "rare_unequal_depth", "continuum"):
        simulated = simulate_cells(scenario, donors=18, cells=290, seed=seed)
        obs = simulated.obs
        position = obs.donor_id.str.rsplit("-", n=1).str[-1].astype(int)
        training = position < 10
        locations = {"basal": (0, 0), "activated": (2, 1), "resting": (0, 0), "emergent": (6, 4)}
        coordinates = np.array([locations[label] for label in obs.state], float)
        if scenario == "continuum":
            coordinates[obs.state.eq("emergent")] *= .50
        coordinates += rng.normal(0, .24, size=coordinates.shape)
        anchor_columns = ["species", "condition", "cell_type"]
        options = {name: obs.loc[training, name].to_numpy() for name in anchor_columns}
        model = fit_state_dictionary(coordinates[training], donor=obs.loc[training, "donor_id"].to_numpy(),
                                     seed=seed, **options)
        hold = obs.loc[~training]
        assigned = model.transform(coordinates[~training], species=hold.species.to_numpy(), cell_type=hold.cell_type.to_numpy())
        truth = hold.state.eq("emergent").to_numpy()
        novelty_call = np.array(["novel" in label for label in assigned.status])
        counts = state_occupancy(assigned, species=hold.species.to_numpy(), condition=hold.condition.to_numpy(),
                                 donor=hold.donor_id.to_numpy(), cell_type=hold.cell_type.to_numpy(), min_parent_cells=20)
        output[scenario] = {
            "emergent_cells": int(truth.sum()), "correctly_detected": int(np.sum(truth & novelty_call)),
            "false_novelty_calls": int(np.sum(~truth & novelty_call)),
            "discovery_labels": model.status_by_label,
            "heldout_donor_occupancy": counts.loc[counts.state.str.contains("novel|unresolved")]
            .astype(object).where(pd.notna(counts), None).to_dict(orient="records"),
        }
    return output


def _panel_cells(seed, donors, prefix, shift):
    rng = np.random.default_rng(seed)
    rows, arrays = [], []
    for species in ("A", "B"):
        for condition in (0, 1):
            group = 1.0 if (species, condition) == ("A", 1) else 0.0
            driver = rng.normal(0, .40, size=donors)
            driver -= driver.mean()
            proxy = rng.normal(0, .65, size=donors)
            proxy -= proxy.mean()
            proxy += group * shift
            for i in range(donors):
                means = np.array([2.2*group + driver[i], proxy[i],
                                  .70*group + 1.3*proxy[i], .35*group + .85*proxy[i]])
                values = rng.normal(means, [.75, .80, .65, .65], size=(120, 4))
                arrays.append(values)
                rows += [(species, condition, f"{prefix}-{species}-{condition}-{i}",
                          f"{species}-{prefix}", "type", "state")] * len(values)
    return np.vstack(arrays), pd.DataFrame(rows, columns=["species", "condition", "donor_id", "study", "cell_type", "state"])


def _panel_gain(data, tested, schema, panel, draws=0, reference_weight=.5, *, capture_coordinates=False):
    score = evaluate_reporter_panel(data, tested, schema, panel, ((2, 3),), n_resamples=draws,
                                    reference_weight=reference_weight, capture_coordinates=capture_coordinates)
    output = {"sources": score.scores, "intervals": score.bootstrap_intervals,
              "bootstrap_draws": score.successful_draws}
    if capture_coordinates:
        output["coordinates"] = score.coordinates
    return output


def _joint_selection(frontier):
    eligible = [i for i in frontier if i["training_direct_coverage"] >= .8
                and i["inner_heldout_reporter_gain"] is not None and i["inner_heldout_reporter_gain"] > 0]
    return min(eligible, key=lambda item: (item["cardinality"], -item["inner_heldout_reporter_gain"])) if eligible else None


def _pair_bootstrap(aliquots, rng):
    from scdecode.reporters import _align

    left, right = _align(*aliquots), aliquots[1]
    indexed = right.take(np.arange(len(right.obs)), obs=right.obs.assign(_input_row=np.arange(len(right.obs))))
    sample = resample_donors(indexed, rng)
    return left.take(sample.obs._input_row.to_numpy(), obs=sample.obs), sample


def _joint_stability(candidate_sets, schema, train_aliquots, tuning, summaries, fitted, rng):
    def choose(result, source, weight=.5):
        frontier = []
        for genes in candidate_sets:
            energy = evaluate_panel(result, genes).overall.molecular_fraction
            gain = _panel_gain(source, tuning, schema, genes, reference_weight=weight)
            frontier.append({"genes": genes, "cardinality": len(genes), "training_direct_coverage": energy,
                             "inner_heldout_reporter_gain": gain["sources"]["overall"]["relative_improvement"]})
        selected = _joint_selection(frontier)
        return None if selected is None else selected["genes"]

    by_reference = {weight: choose(result, train_aliquots, weight) for weight, result in fitted.reference_results.items()}
    by_donor = []
    for _ in range(12):
        draw = int(rng.integers(2**32))
        sample = resample_donors(summaries, np.random.default_rng(draw))
        paired = _pair_bootstrap(train_aliquots, np.random.default_rng(draw))
        effect = fit(sample, schema, metric=fitted.metric, references=(.5,))
        by_donor.append(choose(effect.primary, paired))
    return {"reference_panels": by_reference, "discovery_cluster_resample_panels": by_donor,
            "resampling_design": "Conditional on the fixed tuning cohort, state dictionary and feature universe."}


def panel_benchmark(seed):
    schema = Schema(("type",), (("state",),), ("direct", "correlated_proxy", "reporter_1", "reporter_2"),
                    ((0, 1), (2, 3)), (True,))
    train = _panel_cells(seed, 18, "discover", 0)
    tuning = _panel_cells(seed + 1, 12, "tune", .55)
    test = _panel_cells(seed + 2, 18, "test", .55)
    train_data, tune_data, test_data = [split_aliquots(matrix, obs, schema, seed=seed + i)
                                        for i, (matrix, obs) in enumerate((train, tuning, test))]
    train_summary = summarize(*train, schema)
    discovered = fit(train_summary, schema)
    frozen_summary = summarize(*test, schema)
    frozen = fit(frozen_summary, discovered.schema, metric=discovered.metric,
                 fixed_controls=discovered.controls, references=(.5,))
    available = (0, 1)
    frontier = []
    for size in range(1, len(available) + 1):
        for panel in combinations(available, size):
            score = _panel_gain(train_data, tune_data, schema, panel)
            item = evaluate_panel(discovered.primary, panel).overall
            frontier.append({
                "genes": panel, "cardinality": size, "training_direct_coverage": item.molecular_fraction,
                "inner_heldout_reporter_gain": score["sources"]["overall"]["relative_improvement"],
            })
    predictor = max(frontier, key=lambda item: (item["inner_heldout_reporter_gain"], -item["cardinality"]))
    direct_solution = solve_panel(discovered.primary, {"overall": .8}, candidate_genes=available)
    faithful = next((item for item in frontier if item["genes"] == direct_solution.genes), None)
    joint = _joint_selection(frontier)
    boot = [discovered.primary]
    rng = np.random.default_rng(seed)
    for _ in range(32):
        selection = resample_donors(train_summary, rng)
        boot.append(fit(selection, schema, metric=discovered.metric, references=(.5,)).primary)
    attribution = direct_attribution(discovered.primary)
    result = {
        "genes": schema.genes, "frontier_screen": frontier,
        "certified_direct_subset": direct_solution,
        "direct_coordinate_energy": attribution.gene_energy,
        "bootstrap_selection_stability": panel_stability(boot, {"overall": .8}, candidate_genes=available),
        "reference_selection_stability": panel_stability(discovered.reference_results.values(), {"overall": .8}, candidate_genes=available),
        "joint_stability": _joint_stability([item["genes"] for item in frontier], schema,
                                            train_data, tune_data, train_summary, discovered, rng),
        "group_summary": "The proxy has zero designed discovery-arm mean contrast and predicts held-out reporter shifts under a deliberately shifted cohort.",
        "fixed_panel_validation": {},
    }
    for label, entry in (("faithful", faithful), ("reconstruction", predictor), ("joint", joint)):
        if entry is None:
            result["fixed_panel_validation"][label] = {"status": "infeasible_in_discovery"}
            continue
        selected = entry["genes"]
        measured = _panel_gain(train_data, test_data, schema, selected, draws=79, capture_coordinates=True)
        interval = measured["intervals"]["overall"]
        direct = evaluate_panel(frozen.primary, selected).overall.molecular_fraction
        result["fixed_panel_validation"][label] = {
            "selected": selected,
            "molecular_coverage": direct,
            "independent_reporter_evaluation": measured,
            "joint_confirmation": bool(direct is not None and direct >= .8 and interval is not None and interval[0] > 0),
        }
    return result


def geometry_sensitivity(seed):
    simulated = simulate_cells("mixed", donors=14, cells=280, seed=seed)
    alternate = replace(simulated.schema, modules=((0, 2, 4), (1, 3, 5)))
    subsets = [simulated.schema, alternate]
    output = {}
    for schema in subsets:
        summary = summarize(simulated.matrix, simulated.obs, schema)
        tag = "registered_partition" if schema == simulated.schema else "alternate_partition"
        point = fit(summary, schema, references=(.5,))
        output[tag] = _energy_record(point.primary)
        if tag == "registered_partition":
            ratio = fit(summary, schema, metric=point.metric, references=(.5,), transport="logratio")
            output["interior_logratio_sensitivity"] = _energy_record(ratio.primary)
            for fraction in (.05, .2, .4):
                scaled = fit(summary, schema, metric_options={"scale_floor": fraction}, references=(.5,))
                output[f"scale_floor_{fraction}"] = _energy_record(scaled.primary)
    output["correlation_geometry"] = correlation_geometry()
    return output


def correlation_geometry():
    shared = np.full((3, 3), .7)
    np.fill_diagonal(shared, 1)
    control = np.eye(3)
    disease = np.eye(3)
    disease[1, 2] = disease[2, 1] = -.8
    offdiagonal = np.tril_indices(3, -1)
    fisher = np.eye(3)
    lower = np.tanh(np.arctanh(shared[offdiagonal]) + np.arctanh(disease[offdiagonal]))
    fisher[offdiagonal] = lower
    fisher.T[offdiagonal] = lower
    gft = gft_to_correlation(correlation_to_gft(shared) + correlation_to_gft(disease) - correlation_to_gft(control))

    def normalized_cholesky(matrix):
        factor = np.linalg.cholesky(matrix)
        return factor / np.diag(factor)[:, None]

    def transport(order):
        chart = [normalized_cholesky(matrix[np.ix_(order, order)]) for matrix in (shared, control, disease)]
        factor = chart[0] + chart[2] - chart[1]
        matrix = factor @ factor.T
        sd = np.sqrt(np.diag(matrix))
        value = matrix / (sd[:, None] * sd)
        inverse = np.argsort(order)
        return value[np.ix_(inverse, inverse)]

    first, permuted = transport([0, 1, 2]), transport([2, 0, 1])
    return {"elementwise_fisher_min_eigenvalue": float(np.linalg.eigvalsh(fisher)[0]),
            "generalized_fisher_min_eigenvalue": float(np.linalg.eigvalsh(gft)[0]),
            "cholesky_gene_order_max_difference": float(np.max(np.abs(first - permuted))),
            "cholesky_min_eigenvalue": float(np.linalg.eigvalsh(first)[0])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--output", type=Path, default=Path("results/simulation"))
    args = parser.parse_args()
    started = perf_counter()
    write_json(args.output / "mean_only_calibration.json", null_benchmark())
    write_json(args.output / "cell_scenarios.json", cell_benchmark(args.repeats, args.seed))
    write_json(args.output / "state_matching.json", state_benchmark(args.seed))
    write_json(args.output / "panel_validation.json", panel_benchmark(args.seed))
    write_json(args.output / "geometry_sensitivity.json", geometry_sensitivity(args.seed))
    write_json(args.output / "runtime.json", {"wall_seconds": perf_counter() - started,
                                             "seed": args.seed, "cell_repeats_per_scenario": args.repeats})


if __name__ == "__main__":
    main()
