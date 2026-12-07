"""Build the deterministic, synthetic scDECODE AnnData example inputs."""

import argparse
import json
from pathlib import Path

from anndata import AnnData
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


SPECIES = ("Species A", "Species B")
MOLECULAR_GENES = (
    "response_1", "response_2", "epithelial_marker",
    "immune_marker", "state_marker", "stability_marker",
)
NORMALIZATION_GENES = ("reference_1", "reference_2")
ORTHOLOGS = (*MOLECULAR_GENES, *NORMALIZATION_GENES)
STATES = {
    "Epithelial": ["Basal", "Activated"],
    "Immune": ["Resting", "Activated"],
}
SEED = 1729
DONORS_PER_ARM = 16
CELLS_PER_DONOR = 112


def simulate_species(species_index, rng):
    """Simulate independent donors with a seeded cell-type and count model."""
    species = SPECIES[species_index]
    prefix = ("a", "b")[species_index]
    blocks = []
    observations = []
    for condition in (0, 1):
        for donor in range(DONORS_PER_ARM):
            donor_id = f"{prefix}-{condition}-{donor + 1:02d}"
            # Fixed small unresolved groups preserve the assay-support example.
            available = CELLS_PER_DONOR - 6
            epithelial_fraction = (0.59 - 0.17 * condition) if species_index == 0 else (0.53 + 0.02 * condition)
            epithelial_fraction += rng.uniform(-0.035, 0.035)
            epithelial = round(available * epithelial_fraction)
            immune = available - epithelial
            activated_fraction = (0.27 + 0.17 * condition) if species_index == 0 else (0.39 - 0.02 * condition)
            epithelial_activated = round(epithelial * (activated_fraction + rng.uniform(-0.035, 0.035)))
            immune_activated = round(immune * (0.37 + rng.uniform(-0.035, 0.035)))
            groups = (
                ("Epithelial", "Basal", epithelial - epithelial_activated),
                ("Epithelial", "Activated", epithelial_activated),
                ("Epithelial", "Unassigned", 2),
                ("Immune", "Resting", immune - immune_activated),
                ("Immune", "Activated", immune_activated),
                ("Immune", "Unassigned", 2),
                ("Unassigned", "Unassigned", 2),
            )
            donor_shift = rng.normal(0, 0.10, len(ORTHOLOGS))
            donor_shift[-len(NORMALIZATION_GENES):] = 0
            for lineage, state, cells in groups:
                baseline = np.array([7, 8, 3, 3, 6, 11, 15, 18], dtype=float)
                if lineage == "Epithelial":
                    baseline[2] = 20
                if lineage == "Immune":
                    baseline[3] = 22
                if state == "Activated":
                    baseline[4] = 19
                if species_index == 1:
                    baseline[:6] *= [1.35, 0.80, 1.15, 0.80, 1.20, 1.45]
                if condition and lineage == "Epithelial" and state == "Basal":
                    baseline[0] *= 2.8 if species_index == 0 else 0.60
                if condition and lineage == "Immune":
                    baseline[1] *= 1.5
                depth = rng.lognormal(mean=0, sigma=0.20, size=(cells, 1))
                counts = rng.poisson(baseline * np.exp(donor_shift) * depth).astype("int32")
                blocks.append(counts)
                observations.extend([(species, condition, donor_id, "synthetic", lineage, state)] * cells)
    metadata = pd.DataFrame(
        observations,
        columns=["species", "condition", "donor_id", "study", "cell_type", "state"],
    )
    metadata.index = pd.Index(
        [f"{prefix}-cell-{index + 1:05d}" for index in range(len(metadata))],
        name="cell_id",
    )
    variable_names = pd.Index([f"{prefix}_{gene}" for gene in ORTHOLOGS], name="feature_id")
    return AnnData(csr_matrix(np.vstack(blocks)), obs=metadata, var=pd.DataFrame(index=variable_names))


def write_demo(output):
    """Write two count matrices, a one-to-one crosswalk, and a fit configuration."""
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    species_files = {"Species A": "species-a.h5ad", "Species B": "species-b.h5ad"}
    for index, species in enumerate(SPECIES):
        dataset = simulate_species(index, rng)
        dataset.uns["provenance"] = {"source": "synthetic scDECODE tutorial", "seed": SEED}
        dataset.write_h5ad(output / species_files[species], compression="gzip")
    crosswalk = pd.DataFrame(
        {
            "ortholog_id": ORTHOLOGS,
            "Species A": [f"a_{gene}" for gene in ORTHOLOGS],
            "Species B": [f"b_{gene}" for gene in ORTHOLOGS],
        }
    )
    crosswalk.to_csv(output / "orthologs.tsv", sep="\t", index=False)
    config = {
        "method": "moment",
        "comparison": "Synthetic disease response",
        "species": list(SPECIES),
        "datasets": species_files,
        "orthologs": "orthologs.tsv",
        "analysis": {
            "molecular_genes": list(MOLECULAR_GENES),
            "normalization_genes": list(NORMALIZATION_GENES),
            "modules": [
                ["response_1", "response_2"],
                ["epithelial_marker", "immune_marker"],
                ["state_marker", "stability_marker"],
            ],
            "state_levels": STATES,
            "min_donors": 8,
            "summary_options": {"min_cells": 8},
        },
        "bootstrap_draws": 99,
        "bootstrap_seed": SEED,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("demo"))
    arguments = parser.parse_args()
    write_demo(arguments.output)


if __name__ == "__main__":
    main()
