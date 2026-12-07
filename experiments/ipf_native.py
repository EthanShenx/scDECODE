"""Run the frozen native comparisons on discovery donor pseudobulks."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from experiments.ipf_rankings import native_readouts
from scdecode.benchmarks import (CAMO_REF, SINGIST_REF, NativeBenchmark, PseudobulkContrast,
                                 _clustered_effect, _fdr, _gene_pvalues, run_camo, run_singist)
from scdecode.estimate import UnsupportedDesign, adjusted_design

DISCOVERY = {"GSE136831", "GSE141259"}


def write_tsv(path, table):
    temp = path.with_name(path.name + ".tmp")
    table.to_csv(temp, sep="\t", index=False)
    temp.replace(path)


def resamples(obs, draws, seed):
    units = obs[["species", "study", "condition", "donor_id"]].drop_duplicates()
    if units.duplicated(["species", "donor_id"]).any():
        raise ValueError("A discovery donor has conflicting study or condition assignments.")
    records = []
    for draw in range(1, draws + 1):
        rng = np.random.default_rng(np.random.SeedSequence([seed, draw]))
        for (species, study, arm), group in units.groupby(["species", "study", "condition"], sort=True):
            ids = sorted(group.donor_id)
            for slot, donor in enumerate(rng.choice(ids, size=len(ids), replace=True)):
                records.append((draw, species, study, arm, donor, f"{species}:{study}:{arm}:copy{slot}"))
    return pd.DataFrame(records, columns=["draw", "species", "study", "condition", "source_donor_id", "donor_id"])


def fit_block(block, expression, genes, covariates):
    changes, variances, pvalues, support = {}, {}, {}, {}
    for species in ("human", "mouse"):
        ix = np.flatnonzero(block.species.eq(species))
        meta = block.iloc[ix].reset_index(drop=True)
        values = expression[ix]
        change, variance, df, diagnostic = _clustered_effect(values, meta, covariates[species], "study", 3)
        changes[species], variances[species], support[species] = change, variance, diagnostic
        pvalues[species] = _gene_pvalues(change, variance, df)
        if species == "human":
            design = adjusted_design(meta, covariates=covariates[species], study="study", min_donors=3)
            retained = values[design.rows]
            coef = np.linalg.lstsq(design.matrix, retained, rcond=None)[0]
            residualized = retained - design.matrix[:, 2:] @ coef[2:]
            human = meta.iloc[design.rows].reset_index(drop=True)
            order = np.argsort(human.donor_id.to_numpy(), kind="stable")
            human = human.iloc[order].reset_index(drop=True)
            residualized = residualized[order]
    response = pd.DataFrame(changes, index=genes)
    raw_p = pd.DataFrame(pvalues, index=genes)
    adjusted = pd.DataFrame({s: _fdr(p) for s, p in pvalues.items()}, index=genes)
    model = PseudobulkContrast(("human", "mouse"), pd.DataFrame(expression, columns=genes),
                               response, np.sqrt(pd.DataFrame(variances, index=genes)), raw_p, adjusted,
                               pd.DataFrame(), pd.DataFrame(), support, "raw")
    return model, human, residualized


def singist_batches(reference, human, models, genes, pathways, native_args, workers):
    names = sorted(pathways)
    groups = [names[i:i+5] for i in range(0, len(names), 5)]
    def run(item):
        index, paths = item
        # Pathway fits are independent. Stable alphabetical batches preserve
        # the same seeds and execution order for any requested worker count.
        seed = int(np.random.SeedSequence([native_args["seed"], 137, index]).generate_state(1)[0] % (2**31-1))
        return run_singist(reference, human, models, genes=genes, model_species="mouse",
                           pathways={name: pathways[name] for name in paths}, **{**native_args, "seed": seed})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, enumerate(groups)))
    tables = {}
    for group, result in zip(groups, results):
        for key, frame in result.tables.items():
            tables.setdefault(key, []).append(frame)
        if "scores" not in result.tables:
            tables.setdefault("scores", []).append(pd.DataFrame({"pathway":group, "status":result.status,
                                                                 "message":result.message}))
    combined = {key: pd.concat(pieces, ignore_index=True) for key, pieces in tables.items()}
    completed = sum(x.status == "completed" for x in results)
    msg = f"{completed}/{len(groups)} native five-pathway batches have supported output"
    return NativeBenchmark("singIST", "completed" if completed else "failed", SINGIST_REF, msg, combined,
                           next((x.session_info for x in results if x.session_info), None))


def collect(obs, values, genes, covariates, members, args, log_dir, task):
    if members.duplicated(["pathway", "gene"]).any() or members[["pathway", "gene"]].isna().any().any():
        raise ValueError("Pathway members must be unique, with nonempty gene and pathway IDs.")
    pathways = {name: tuple(g.gene) for name, g in members.groupby("pathway", sort=True)}
    if not set(members.gene) <= set(genes):
        raise ValueError("Registered pathway genes are missing from the discovery expression matrix.")
    if task == "panel":
        allowed = set(members.gene)
        keep = np.array([g in allowed for g in genes])
        genes, values = genes[keep], values[:, keep]
    models, reference, human_obs, camo, problems, effects = {}, {}, {}, {}, {}, []
    native_args = dict(seed=args.seed, permutations=args.permutations, rscript=args.rscript,
                       library=args.library, timeout=args.timeout)
    cells = sorted(obs.cell_type.unique())
    for cell in cells:
        block = obs.loc[obs.cell_type.eq(cell)].reset_index(drop=True)
        try:
            models[cell], human_obs[cell], reference[cell] = fit_block(
                block, values[block.profile_index.to_numpy()], genes, covariates)
        except UnsupportedDesign as err:
            problems[cell] = str(err)
            camo[cell] = NativeBenchmark("CAMO", "not_run", CAMO_REF, str(err))
            continue
        model = models[cell]
        effects.append(model.log2_fold_change.rename_axis("gene").reset_index().assign(method="pseudobulk", cell_type=cell))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {cell:pool.submit(run_camo, models[cell], pathways=pathways, **native_args) for cell in models}
        camo.update({cell: task.result() for cell,task in pending.items()})
    if len(models) != len(cells) or len(models) < 2:
        sing = NativeBenchmark("singIST", "not_run", SINGIST_REF, "Unsupported registered multiblock donor design")
    else:
        first = human_obs[cells[0]]
        labels = ["donor_id", "condition", "study", *covariates["human"]]
        if any(not first[labels].equals(human_obs[cell][labels]) for cell in cells[1:]):
            sing = NativeBenchmark("singIST", "not_run", SINGIST_REF,
                                   "Discovery donor rows differ across the registered human blocks")
        else:
            sing = singist_batches(reference, first, models, genes, pathways, native_args, args.workers)
    universe = pd.MultiIndex.from_product([cells, sorted(pathways)], names=["cell_type", "pathway"]).to_frame(index=False)
    scores = native_readouts(universe, members, camo, sing)
    sing_paths = sing.tables.get("scores", pd.DataFrame())
    if not sing_paths.empty and {"status", "pathway", "message"} <= set(sing_paths):
        for rec in sing_paths.itertuples():
            if rec.status != "completed":
                mask = scores.method.eq("singIST") & scores.pathway.eq(rec.pathway) & scores.value.isna()
                scores.loc[mask, "reason"] = f"{rec.status}: {rec.message}"
    log_dir.mkdir(exist_ok=True, parents=True)
    runs = {f"CAMO_{i}": (cell, camo[cell]) for i, cell in enumerate(cells)}
    runs["singIST"] = ("all", sing)
    report = {"seed": args.seed, "permutations": args.permutations, "task": task, "singist_batch_size":5,
              "singist_seed":"uint32 SeedSequence([seed,137,zero_based_sorted_batch_index]) modulo (2**31-1)",
              "covariates": covariates, "unsupported_blocks": problems, "methods": {}}
    for key, (cell, result) in runs.items():
        report["methods"][key] = {"cell_type": cell, "status": result.status, "message": result.message,
                                  "source_ref": result.source_ref}
        for table, frame in result.tables.items():
            write_tsv(log_dir / f"{key}_{table}.tsv", frame)
        if result.session_info:
            (log_dir / f"{key}.session.txt").write_text(result.session_info)
    (log_dir/"run.json").write_text(json.dumps(report, indent=2) + "\n")
    stats = pd.concat(effects, ignore_index=True) if effects else pd.DataFrame(columns=["gene","human","mouse","method","cell_type"])
    return scores, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["primary", "panel", "draws"])
    p.add_argument("--design", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--rscript", type=Path)
    p.add_argument("--library", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--permutations", type=int, default=99)
    p.add_argument("--timeout", type=int, default=21600)
    p.add_argument("--workers", type=int, default=1, help="Concurrent independent native R processes")
    p.add_argument("--draws", type=int, default=200)
    p.add_argument("--draw", type=int, default=0)
    args = p.parse_args()
    design = args.design
    locked = json.loads((design/"design.lock.json").read_text())["files"]
    needed = ["discovery_profiles.tsv", "discovery_design.json"]
    if args.task != "draws":
        needed += ["discovery_gene_logcpm.npz", "weights.tsv" if args.task == "primary" else "candidate_members.tsv"]
    for name in needed:
        with (design/name).open("rb") as handle:
            if hashlib.file_digest(handle,"sha256").hexdigest() != locked[name]:
                raise ValueError(f"Discovery input differs from design lock: {name}")
    obs = pd.read_csv(design/"discovery_profiles.tsv", sep="\t", dtype={"donor_id":str, "study":str})
    if set(obs.study) != DISCOVERY or obs.duplicated(["species","cell_type","donor_id"]).any():
        raise ValueError("Expected one row per discovery donor and cell type, confined to Adams and Strunz.")
    if not np.array_equal(obs.profile_index, np.arange(len(obs))):
        raise ValueError("Discovery profile_index must match the original expression row order.")
    args.output.mkdir(exist_ok=True, parents=True)
    stability = args.output/"native_stability"
    if args.task == "draws":
        stability.mkdir(exist_ok=True)
        write_tsv(stability/"draw_donors.tsv", resamples(obs, args.draws, args.seed))
        return
    if args.rscript is None or args.library is None:
        p.error("native fits require --rscript and --library")
    if min(args.workers, args.permutations, args.timeout) <= 0:
        p.error("native workers, permutations and timeout must be positive")
    subprocess.run([str(args.rscript), "--vanilla", "-e",
                    'stopifnot(as.character(getRversion())=="4.4.0",'
                    'as.character(packageVersion("CAMO"))=="1.0",as.character(packageVersion("singIST"))=="0.99.62")'],
                   check=True)
    with np.load(design/"discovery_gene_logcpm.npz", allow_pickle=False) as matrix:
        values, genes = matrix["values"], matrix["genes"].astype(str)
    if values.shape != (len(obs), len(genes)) or len(set(genes)) != len(genes) or not np.isfinite(values).all():
        raise ValueError("Invalid discovery gene-expression matrix.")
    if args.draw:
        table = pd.read_csv(stability/"draw_donors.tsv", sep="\t", dtype={"source_donor_id":str, "donor_id":str})
        draw = table.loc[table.draw.eq(args.draw)]
        if draw.empty:
            raise ValueError(f"No registered bootstrap draw {args.draw}")
        obs = draw.merge(obs.rename(columns={"donor_id":"source_donor_id"}),
                         on=["species","study","condition","source_donor_id"], validate="many_to_many")
        out = stability / f"draw-{args.draw:04d}"
    else:
        out = args.output
    out.mkdir(parents=True, exist_ok=True)
    members = pd.read_csv(design/("weights.tsv" if args.task == "primary" else "candidate_members.tsv"), sep="\t")
    if "cell_type" in members:
        raise ValueError("This multiblock native run requires the frozen common pathway registry.")
    cov = json.loads((design/"discovery_design.json").read_text())["covariates"]
    start = time.monotonic()
    scores, effects = collect(obs, values, genes, cov, members, args, out/f"native_{args.task}_details", args.task)
    suffix = "" if args.task == "primary" else "_panel"
    write_tsv(out/f"native{suffix}.tsv", scores)
    write_tsv(out/f"native_pseudobulk_effects{suffix}.tsv", effects)
    print(f"{args.task} draw {args.draw}, {scores.value.notna().sum()}/{len(scores)} scores, "
          f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
