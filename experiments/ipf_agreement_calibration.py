"""Negative calibration for a discovery-donor claim of positive method agreement.

The three score functions are absolute differences of simulated, correlated
mean-response measurements with known population rank agreement. Shared donors,
pathway dependence, discovery covariates and the availability of each cell
class follow the frozen discovery design. Native CAMO and singIST are nonlinear
and require a separate validated paired-refitting analysis for a positive claim.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ipf_calibration import (
    atomic_table, checksum, cp, noise, nuisance, read, standardize_rank, weight_vector, write_json,
)
from experiments.ipf_native import resamples
from experiments.ipf_rankings import KEY, _donor_matrix
from scdecode.estimate import UnsupportedDesign

SCENARIOS = ("independent_two_nulls", "shared_noise_two_nulls", "shared_noise_one_null")


def scheduled_bank(obs, masks, cov, schedule):
    """Use the identical source donors and copies for each actual planned native refit."""
    lookup = pd.Index(obs.donor_id)
    source = [np.arange(len(obs)), *[lookup.get_indexer(b.source_donor_id) for _, b in schedule.groupby("draw", sort=True)]]
    w = {c: np.full((len(source), len(obs)), np.nan) for c in masks}
    failures = Counter()
    for b, rows in enumerate(source):
        if (rows < 0).any() or len(rows) != len(obs):
            raise ValueError("Native resampling schedule does not match discovery donors")
        selected = obs.iloc[rows].reset_index(drop=True).copy()
        selected["donor_id"] = np.arange(len(rows))
        for c, mask in masks.items():
            try:
                linear = weight_vector(selected, mask[rows], cov)
            except UnsupportedDesign as err:
                if b == 0:
                    raise
                failures[str(err)] += 1
                continue
            w[c][b] = np.bincount(rows,weights=linear,minlength=len(obs))
    return w,dict(failures)


def prepare(root, draws, seed):
    d = root/"analysis/design"
    names = ["discovery_design.json", "universe.tsv", "discovery_pathways.tsv"]
    locked = json.loads((d/"design.lock.json").read_text())["files"]
    hashes = {n: checksum(d/n) for n in names}
    if any(locked.get(n) != h for n, h in hashes.items()):
        raise ValueError("Discovery data differ from the frozen design")
    cov = json.loads((d/names[0]).read_text())["covariates"]
    u = read(d/names[1])[KEY].sort_values(KEY)
    sizes = u.groupby("cell_type").size()
    u = u[u.cell_type.isin(sizes[sizes >= 20].index)]
    if u.empty or u.duplicated().any():
        raise ValueError("Empty or duplicate discovery targets")
    idx = pd.MultiIndex.from_frame(u)
    obs, values = _donor_matrix(read(d/names[2]), idx, cov)
    schedule = resamples(obs, draws, seed)
    cols = {c: np.flatnonzero(u.cell_type.to_numpy() == c) for c in u.cell_type.unique()}
    species = []
    failures = {}
    for sp in ("human", "mouse"):
        keep = obs.species.eq(sp).to_numpy()
        ds = obs[keep].reset_index(drop=True)
        x = values[keep]
        resid, scale, _ = nuisance(ds, x, cols, cov[sp])
        masks = {c: np.isfinite(x[:, ids[0]]) for c, ids in cols.items()}
        weights, failures[sp] = scheduled_bank(ds, masks, cov[sp], schedule[schedule.species == sp])
        species.append((resid, scale, weights, ds.condition.to_numpy()))
    valid = np.logical_and.reduce([np.isfinite(b).all(axis=1) for _, _, w, _ in species for b in w.values()])
    if not valid[0]:
        raise ValueError("Discovery agreement point design unsupported")
    for _, _, w, _ in species:
        for c, b in w.items():
            w[c] = b[valid]
    return (cols, species, len(idx), draws), hashes, failures, int(valid[1:].sum())


def simulate(scenario, rng, state):
    cols, species, n, draws = state
    effects = np.zeros((3,n))
    truth = np.zeros(2)
    for ids in cols.values():
        p = len(ids)
        a = rng.permutation(p)
        u = abs(2*a - (p-1))
        # U and its reversal are symmetric about the median of a; exact ties
        # give both zero population Spearman correlation with a (for any p).
        c = (a + max(1, p//10)) % p if scenario.endswith("one_null") else p-1-u
        for j, v in enumerate((a,u,c)):
            effects[j,ids] = .1 + .55*v/(p-1)
        ranks = standardize_rank(effects[:,ids], axis=1)
        truth += ranks[0] @ ranks[1:].T / len(cols)
    if abs(truth[0]) > 1e-8 or (not scenario.endswith("one_null") and abs(truth[1]) > 1e-8):
        raise RuntimeError("The known population agreement null failed")
    truth[abs(truth) < 1e-8] = 0.
    corr = .85 if scenario.startswith("shared") else 0.
    fitted = {}
    for k, (resid, scale, bank, arm) in enumerate(species):
        sign = 1-2*k
        common = np.sqrt(corr) * noise(rng, len(arm), resid, scale)
        for j in range(3):
            x = common + np.sqrt(1-corr)*noise(rng, len(arm), resid, scale)
            x += sign * .5 * arm[:,None] * effects[j]
            for cell, idx in cols.items():
                result = sign * (bank[cell] @ x[:,idx])
                if k == 0:
                    fitted[cell,j] = result
                else:
                    fitted[cell,j] += result
    vals = 0.
    for cell in cols:
        reference = standardize_rank(abs(fitted[cell,0]), axis=1)
        vals += np.column_stack([np.einsum("ij,ij->i", reference,
                           standardize_rank(abs(fitted[cell,j]), axis=1)) for j in (1,2)])/len(cols)
    draws_ok = np.isfinite(vals[1:]).all(axis=1)
    if draws_ok.sum() >= .9*draws:
        interval = np.quantile(vals[1:][draws_ok], [.05/4,1-.05/4], axis=0)
    else:
        interval = np.full((2,2), np.nan)
    return [int(draws_ok.sum()), *truth, *vals[0], *interval[0], *interval[1]]


def batch(params):
    scenario, start, stop, seed = params
    return [[scenario,i,*simulate(scenario,np.random.default_rng(np.random.SeedSequence(
        [seed,SCENARIOS.index(scenario),i,838])),_STATE)] for i in range(start, stop)]


def main(args):
    global _STATE
    output = args.root/"analysis/calibration/agreement"
    output.mkdir(exist_ok=True, parents=True)
    if (output/"summary.json").exists():
        raise FileExistsError("Completed agreement calibration exists")
    _STATE, hashes, failures, valid = prepare(args.root, args.draws, args.seed)
    jobs = [(s,i,min(i+25,args.repeats),args.seed) for s in SCENARIOS for i in range(0,args.repeats,25)]
    print(f"Agreement calibration, {valid}/{args.draws} design-valid draws.", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for part in pool.map(batch,jobs):
            rows.extend(part)
            if part[-1][1] == args.repeats-1:
                print("Finished",part[-1][0],flush=True)
    cols = ["scenario","run","valid_bootstrap","true_a","true_b","point_a","point_b","lo_a","lo_b","hi_a","hi_b"]
    table = pd.DataFrame(rows,columns=cols)
    atomic_table(table,output/"simulations.tsv")
    overview = []
    for scenario, group in table.groupby("scenario",sort=False):
        g = group.dropna(subset=["lo_a","lo_b"])
        n = len(g)
        both = int(((g.lo_a>0)&(g.lo_b>0)).sum())
        cov = int(((g.lo_a<=g.true_a)&(g.true_a<=g.hi_a)&(g.lo_b<=g.true_b)&(g.true_b<=g.hi_b)).sum())
        a = int((g.lo_a>0).sum())
        overview.append(dict(scenario=scenario, trials=len(group), valid=n, false_joint_positive=both,
            false_joint_rate=both/n if n else np.nan, joint_mc_lo=cp(both,n)[0], joint_mc_hi=cp(both,n)[1],
            false_joint_upper95=cp(both,n)[2], false_positive_for_null_pair_rate=a/n if n else np.nan,
            simultaneous_coverage=cov/n if n else np.nan, coverage_hi=cp(cov,n)[1],
            average_population_rho_b=group.true_b.mean(), average_observed_rho_a=group.point_a.mean()))
    overview = pd.DataFrame(overview)
    atomic_table(overview,output/"scenarios.tsv")
    passed = bool(args.repeats>=2000 and args.draws==200 and (overview.valid>=.9*args.repeats).all()
                  and (overview.false_joint_upper95<=.06).all() and (overview.coverage_hi>=.95).all())
    write_json(dict(completed=True, surrogate_gate_pass=passed, formal_native_consistency_supported=False,
        status="negative_control_for_discovery_agreement_only", repeats=args.repeats, bootstrap_draws=args.draws,
        valid_design_draws=valid, seed=args.seed, discovery_input_sha256=hashes,
        bootstrap_failures=failures, source_sha256=checksum(Path(__file__)),
        targets="Known population Spearman of absolute species-by-disease pathway effects, averaged over discovery classes. Both target correlations zero in two_nulls; the first is zero in one_null.",
        simulation="Three surrogate mean measurements per donor with covariance from discovery residuals; cross-method residual correlation 0 or 0.85. Shared, stratified discovery-donor resamples refit covariate-adjusted responses, rank all three measurements, and form Bonferroni-adjusted percentile intervals for the two correlations. At least 90% of 200 paired draws must be valid. Complete scores on all simulated pathways satisfy the pairwise common-target rule.",
        interpretation="Failure shows a common-donor positive agreement claim can be spurious even for smooth mean-response scores. A pass covers only these surrogates. Formal native agreement additionally requires paired donor refits of the native CAMO and singIST estimators, their ties, filters and abstentions, and design-specific validation of those intervals."
    ),output/"summary.json")
    print("Discovery agreement surrogate calibration pass",passed,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--repeats",type=int,default=2000)
    p.add_argument("--draws",type=int,default=200)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    if min(args.workers,args.repeats)<1 or args.draws<200:
        p.error("At least one worker/simulation and 200 bootstrap draws are required")
    main(args)
