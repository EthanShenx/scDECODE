"""Save a discovery-frozen, held-out simulated landscape for figure examples."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scdecode.simulate import simulate_cells
from scdecode.states import fit_state_dictionary, state_occupancy
from scdecode.viz import write_plot_bundle
from scdecode.viz_data import state_plot_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/simulation/state.plot-data.json"))
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    simulated = simulate_cells("unilateral_emergence", donors=18, cells=290, seed=args.seed)
    obs = simulated.obs.copy()
    anchors = {"basal": (0, 0), "activated": (2, 1), "resting": (0, 0), "emergent": (6, 4)}
    values = np.array([anchors[state] for state in obs.state], dtype=float)
    values += np.random.default_rng(args.seed).normal(0, .24, size=values.shape)
    discovery = (obs.donor_id.str.rsplit("-", n=1).str[-1].astype(int) < 10).to_numpy()
    training = obs.loc[discovery]
    model = fit_state_dictionary(
        values[discovery], species=training.species.to_numpy(), condition=training.condition.to_numpy(),
        donor=training.donor_id.to_numpy(), cell_type=training.cell_type.to_numpy(), seed=args.seed,
    )
    held = obs.loc[~discovery]
    estimated = model.transform(values[~discovery], species=held.species.to_numpy(), cell_type=held.cell_type.to_numpy())
    bounds = state_occupancy(estimated, species=held.species.to_numpy(), condition=held.condition.to_numpy(),
                             donor=held.donor_id.to_numpy(), cell_type=held.cell_type.to_numpy(), min_parent_cells=20)
    records = bounds.astype(object).where(pd.notna(bounds), None).to_dict(orient="records")
    obs["state"] = model.transform(values, species=obs.species.to_numpy(), cell_type=obs.cell_type.to_numpy()).labels
    comparison = "Simulated state emergence"
    tables = state_plot_tables(model, records, obs, values, comparison, discovery=discovery)
    write_plot_bundle(args.output, tables, metadata={
        "comparisons": {comparison: {"species": list(model.species_names), "scenario": "unilateral emergence",
            "seed": args.seed, "embedding": "Discovery-control PCA; displayed points are from held-out units.",
            "limitations": ["Simulated marker geometry, eight held-out biological units per species arm."]}},
        "label_orders": {"species": list(model.species_names), "condition": ["Control", "Disease"]},
    })


if __name__ == "__main__":
    main()
