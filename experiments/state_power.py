"""Measure source ranking as donors and cells per donor increase."""

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from scdecode.cli import write_json
from scdecode.estimate import fit
from scdecode.simulate import simulate_cells
from scdecode.summaries import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=Path("results/simulation/cell_scenarios.json"))
    parser.add_argument("--output", type=Path, default=Path("results/simulation/state_power.json"))
    args = parser.parse_args()
    seeds = [row["seed"] for row in json.loads(args.scenarios.read_text())["state"]["runs"]]
    contrast = {}
    start = perf_counter()
    for donors in (18, 36):
        for cells in (280, 1120):
            results = []
            for seed in seeds:
                simulation = simulate_cells("state", donors=donors, cells=cells, seed=seed)
                summary = summarize(simulation.matrix, simulation.obs, simulation.schema, covariates=("study", "age", "sex"))
                effect = fit(summary, simulation.schema, covariates=("age", "sex"), references=(.5,)).primary
                results.append(effect.component_energies)
            contrast[f"{donors} donors x {cells} cells"] = {
                "runs": len(results),
                "state_top_rank": sum(max(row, key=row.get) == "state" for row in results),
                "median_component_energy": {key: float(np.median([row[key] for row in results])) for key in results[0]},
            }
    scale = 1 if sys.platform == "darwin" else 1024
    write_json(args.output, {"settings": contrast, "seeds": seeds, "wall_seconds": perf_counter() - start,
                             "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 2**20})


if __name__ == "__main__":
    main()
