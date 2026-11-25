"""Compare restricted-gene, matched-donor baselines on the atlas pilot."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from experiments.psoriasis import MODULES, NORMALIZERS, STUDIES, prepare
from scdecode.benchmarks import benchmark_pseudobulk, run_camo, run_singist
from scdecode.cli import write_json
from scdecode.estimate import adjusted_design, UnsupportedDesign


def _records(table):
    return table.astype(object).where(pd.notna(table), None).to_dict(orient="records")


def _native(value):
    return {"status": value.status, "source_ref": value.source_ref, "message": value.message,
            "tables": {label: _records(table) for label, table in value.tables.items()}}


def _aggregate(datasets, feature_ids, *, cell_type=None):
    profiles, counts, size = [], [], []
    for dataset in datasets:
        var_names = dataset.var_names.get_indexer(feature_ids)
        for (donor, condition), indices in dataset.obs.groupby(["donor_id", "condition"], sort=True).indices.items():
            if cell_type:
                indices = indices[dataset.obs.cell_type.iloc[indices].eq(cell_type)]
            if not len(indices):
                continue
            summed = dataset.X[indices].sum(axis=0, dtype=float)
            counts.append(summed[var_names])
            size.append(summed.sum())
            profiles.append((dataset.obs.species.iloc[indices[0]], donor, condition, dataset.obs.study.iloc[indices[0]]))
    return np.asarray(counts), pd.DataFrame(profiles, columns=["species", "donor_id", "condition", "study"]), np.asarray(size)


def _kernel_response(datasets, features, *, seed=42, dimensions=512):
    rng = np.random.default_rng(seed)
    reference = []
    observations = []
    for data in datasets:
        indices = data.var_names.get_indexer(features)
        denominator = data.X[:, data.var_names.isin(NORMALIZERS)].sum(axis=1)
        valid = denominator > 0
        values = np.log1p(1000 * data.X[valid][:, indices] / denominator[valid, None])
        table = data.obs.loc[valid].reset_index(drop=True)
        controls = np.flatnonzero(table.condition.eq(0))
        reference.extend(values[rng.choice(controls, size=256, replace=False)])
        observations.append((values, table))
    samples = np.stack(reference)
    bandwidth = float(np.median(pdist(samples)))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("controls do not identify a positive kernel bandwidth")
    frequencies = rng.normal(size=(len(features), dimensions)) / bandwidth
    phase = rng.uniform(0, 2*np.pi, size=dimensions)
    changes = []
    for values, table in observations:
        donor_vectors, rows = [], []
        for _, part in table.groupby(["donor_id", "condition"], sort=True):
            cells = values[part.index]
            z = np.sqrt(2 / dimensions) * np.cos(cells @ frequencies + phase)
            donor_vectors.append(z.mean(axis=0))
            rows.append(part.iloc[0])
        profiles = pd.DataFrame(rows).reset_index(drop=True)
        design = adjusted_design(profiles, min_donors=2)
        arms = design.weights @ np.asarray(donor_vectors)[design.rows]
        changes.append(arms[1] - arms[0])
    difference = changes[0] - changes[1]
    return {"energy": float(difference @ difference), "gaussian_bandwidth": bandwidth,
            "random_features": dimensions, "seed": seed, "status": "descriptive"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/psoriasis_subset.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/psoriasis/comparators.json"))
    parser.add_argument("--native-library", type=Path)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as archive:
        selected = archive["human_present"] & archive["mouse_present"]
        genes = list(archive["genes"][selected])
        datasets = [prepare(archive, sp, genes, selected) for sp in STUDIES]
    pathway_names = ("epidermal", "inflammatory", "interferon", "endothelial", "fibroblast")
    pathways = {key: tuple(name for name in group if name in genes) for key, group in zip(pathway_names, MODULES)}
    molecular = tuple(name for group in pathways.values() for name in group)
    counts, rows, size = _aggregate(datasets, molecular)
    options = {"genes": molecular, "min_donors": 2, "count_provenance": "corrected", "gene_sets": pathways}
    pseudo = benchmark_pseudobulk(counts, rows, library_sizes=size, **options)
    camera = run_camo(pseudo, pathways=pathways, library=args.native_library, permutations=199, timeout=60)
    blocks, reference, profiles = {}, {}, None
    for cell_type in ("fibroblast", "keratinocyte", "immune", "endothelial"):
        counts, cells, total = _aggregate(datasets, molecular, cell_type=cell_type)
        try:
            block = benchmark_pseudobulk(counts, cells, library_sizes=total, **options)
        except UnsupportedDesign:
            continue
        human = cells.species.eq("human")
        candidate = cells.loc[human, ["condition", "donor_id"]].reset_index(drop=True)
        if profiles is None:
            profiles = candidate
        if profiles.equals(candidate):
            blocks[cell_type] = block
            reference[cell_type] = block.log2_cpm.loc[human].to_numpy()
    if profiles is not None:
        singer = run_singist(reference, profiles, blocks, genes=molecular, model_species="mouse",
                            pathways=pathways, library=args.native_library, permutations=99, timeout=80)
        singist = _native(singer)
    else:
        singist = {"status": "not_run", "message": "No eligible matched cell-type donor blocks."}
    write_json(args.output, {
        "status": "descriptive_feasibility",
        "units": {"human": "three donors per arm", "mouse": "two independent pools per arm with unequal animals per pool"},
        "normalization": "Donor pseudobulk denominators include the restricted shared feature registry, not whole-transcriptome UMIs.",
        "pseudobulk_distances": _records(pseudo.distances.reset_index()),
        "pseudobulk_interactions": _records(pseudo.interaction.rename_axis("gene").reset_index()),
        "kernel_response": _kernel_response(datasets, molecular),
        "CAMO": _native(camera), "singIST": singist,
    })


if __name__ == "__main__":
    main()
