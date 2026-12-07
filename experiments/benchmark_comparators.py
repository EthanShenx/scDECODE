"""Reproduce the matched donor-level synthetic comparator stress case.

Run from the repository with ``python -m experiments.benchmark_comparators``.
Supply ``--r-library`` for a dedicated installation of the pinned R packages.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from scdecode.benchmarks import benchmark_pseudobulk, run_camo, run_singist


def _simulate(seed: int, donors_per_arm: int):
    rng = np.random.default_rng(seed)
    species = np.tile(np.repeat(["human", "mouse"], donors_per_arm), 2)
    condition = np.repeat([0, 1], 2 * donors_per_arm)
    opposed = np.r_[np.repeat(1.75, 12), np.zeros(36)]
    shared = np.r_[np.zeros(12), np.repeat(1.25, 12), np.zeros(24)]
    response = np.where(species[:, None] == "human", 1, -1) * opposed + shared
    profiles = pd.DataFrame({
        "species": species,
        "condition": condition,
        "donor_id": np.arange(len(species)),
        "study": species,
    })
    genes = tuple(f"gene{i:02}" for i in range(48))
    pathways = {"opposed": genes[:12], "shared": genes[12:24], "null": genes[24:]}
    counts = {}
    for block, scale in [("T cells", 1.0), ("Myeloid", 0.65)]:
        log_counts = 4 + (species[:, None] == "mouse") * 0.3 + condition[:, None] * response * scale
        counts[block] = np.rint(np.exp2(log_counts + rng.normal(size=(len(species), len(genes))) * 0.2))
    return profiles, genes, pathways, counts


def _write_pseudobulk(output: Path, contrasts) -> list[str]:
    distances = pd.concat({name: fit.distances for name, fit in contrasts.items()}, names=["block"])
    effects = []
    for name, fit in contrasts.items():
        tables = {
            "species_log2_fold_change": fit.log2_fold_change,
            "species_standard_error": fit.standard_error,
            "species_pvalue": fit.pvalue,
            "species_adjusted_pvalue": fit.adjusted_pvalue,
        }
        table = fit.interaction.join([value.add_prefix(f"{column}_") for column, value in tables.items()])
        effects.append(table.assign(block=name))
    distance_name, effect_name = "pseudobulk_distances.tsv", "pseudobulk_effects.tsv"
    distances.to_csv(output / distance_name, sep="\t")
    pd.concat(effects).to_csv(output / effect_name, sep="\t")
    return [distance_name, effect_name]


def _write_native(output: Path, result, runtime: float) -> tuple[list[str], dict]:
    filenames = []
    tag = result.method.lower()
    for table, frame in result.tables.items():
        name = f"{tag}_{table}.tsv"
        frame.to_csv(output / name, sep="\t", index=False)
        filenames.append(name)
    if result.session_info:
        name = f"{tag}_session.txt"
        (output / name).write_text(result.session_info, encoding="utf-8")
        filenames.append(name)
    return filenames, {
        "status": result.status,
        "source_ref": result.source_ref,
        "message": result.message,
        "runtime_seconds": runtime,
        "files": filenames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/benchmarks"))
    parser.add_argument("--r-library", type=Path)
    parser.add_argument("--rscript", help="Rscript executable (defaults to SCDECODE_RSCRIPT or PATH)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--donors-per-arm", type=int, default=15)
    parser.add_argument("--permutations", type=int, default=19)
    parser.add_argument("--native-timeout", type=float, default=120)
    args = parser.parse_args()
    if args.donors_per_arm < 3 or args.permutations < 1:
        parser.error("Use at least three independent donors per arm and one permutation.")

    profiles, genes, pathways, counts = _simulate(args.seed, args.donors_per_arm)
    library_size = np.full(len(profiles), 1e6)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    block_contrasts = {
        name: benchmark_pseudobulk(values, profiles, genes=genes, library_sizes=library_size, gene_sets=pathways)
        for name, values in counts.items()
    }
    combined = benchmark_pseudobulk(
        np.sum(tuple(counts.values()), axis=0), profiles, genes=genes, library_sizes=library_size * len(counts), gene_sets=pathways,
    )
    baseline_time = time.perf_counter() - start
    files = _write_pseudobulk(args.output, {"whole tissue": combined, **block_contrasts})
    runtime = {
        "rscript": args.rscript, "library": args.r_library, "seed": args.seed,
        "permutations": args.permutations, "timeout": args.native_timeout,
    }
    native = {}
    start = time.perf_counter()
    camo = run_camo(combined, pathways=pathways, **runtime)
    found, native[camo.method] = _write_native(args.output, camo, time.perf_counter() - start)
    files.extend(found)

    reference = profiles["species"] == "human"
    reference_blocks = {name: fit.log2_cpm.loc[reference].to_numpy() for name, fit in block_contrasts.items()}
    start = time.perf_counter()
    singist = run_singist(
        reference_blocks, profiles.loc[reference], block_contrasts, genes=genes, model_species="mouse", pathways=pathways, **runtime,
    )
    found, native[singist.method] = _write_native(args.output, singist, time.perf_counter() - start)
    files.extend(found)

    metadata = {
        "case": "Synthetic donor pseudobulk with shared, opposite and null gene effects",
        "seed": args.seed,
        "n_donors_per_arm_per_species": args.donors_per_arm,
        "n_donors": len(profiles),
        "n_orthologs": len(genes),
        "blocks": list(counts),
        "native_permutations": args.permutations,
        "python_runtime_seconds": baseline_time,
        "native": native,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "result_files": files,
    }
    metadata_path = args.output / "comparator_run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(metadata_path.resolve())
    for method, summary in native.items():
        print(f"{method}: {summary['status']}")


if __name__ == "__main__":
    main()
