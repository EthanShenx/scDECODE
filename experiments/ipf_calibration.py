"""Calibrate the locked IPF ranking interval, then run separate post-lock diagnostics.

Run from the repository root with OPENBLAS_NUM_THREADS=1. The simulate command
reads discovery pathways and held-out design metadata only. Synthetic priorities
with known population accuracy test the comparison procedure independently of the
software implementations. The diagnostics command additionally needs frozen
scores and observed replication pathway values.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, rankdata

from experiments.ipf_rankings import KEY, METHODS, _bootstrap_strata, _donor_matrix, _external, _ranking
from scdecode.estimate import UnsupportedDesign, adjusted_design

UNIT = ["species", "donor_id"]
SCENARIOS = (
    "shared_response", "composition_only", "equal_accuracy", "equal_heteroscedastic",
    "one_tied", "advantage_005", "advantage_015", "advantage_030", "human_mean_only",
)


def read(path, **args):
    return pd.read_csv(path, sep="\t", dtype={"donor_id": str}, **args)


def atomic_table(frame, path):
    tmp = path.with_suffix(path.suffix + ".part")
    frame.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)


def write_json(data, path):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cp(k, n):
    """Exact two-sided 95% interval and one-sided upper bound."""
    if not n:
        return (np.nan,) * 3
    return (0.0 if k == 0 else beta.ppf(.025, k, n-k+1),
            1.0 if k == n else beta.ppf(.975, k+1, n-k),
            1.0 if k == n else beta.ppf(.95, k+1, n-k))


def active_design(obs, mask, adjustment):
    return adjusted_design(obs, covariates=adjustment, available=mask, study="study", min_donors=3)


def weight_vector(obs, mask, adjustment):
    design = active_design(obs, mask, adjustment)
    weights = np.zeros(len(obs))
    weights[design.rows] = design.weights[1] - design.weights[0]
    return weights


def get_inputs(directory):
    paths = {k: directory/v for k, v in {
        "settings": "discovery_design.json", "discovery": "discovery_pathways.tsv",
        "profiles": "replication_profiles.tsv", "universe": "replication_universe.tsv",
    }.items()}
    lock = directory/"design.lock.json"
    if lock.exists():
        registered_hashes = json.loads(lock.read_text())["files"]
        for path in paths.values():
            if registered_hashes.get(path.name) != checksum(path):
                raise ValueError(f"Blinded calibration input differs from design lock: {path.name}")
    settings = json.loads(paths["settings"].read_text())
    cov = settings["covariates"]
    rep_cov = settings["replication_covariates"]
    expected_blocks = {s: ["collection_site"] if "collection_site" in cols else []
                       for s, cols in rep_cov.items()}
    if settings.get("replication_bootstrap_strata", expected_blocks) != expected_blocks:
        raise ValueError("Frozen bootstrap strata disagree with the primary ranking evaluator")
    universe = read(paths["universe"])[KEY].sort_values(KEY)
    if universe.duplicated().any():
        raise ValueError("Duplicate targets in replication universe")
    eligible = universe.groupby("cell_type").size()
    universe = universe[universe.cell_type.isin(eligible[eligible >= 20].index)]
    if universe.empty:
        raise ValueError("No registered replication cell class has at least twenty pathways")
    index = pd.MultiIndex.from_frame(universe)
    discovery = read(paths["discovery"])
    dsobs, values = _donor_matrix(discovery, index, cov)
    metadata = [*UNIT, "study", "condition", *dict.fromkeys(v for vs in rep_cov.values() for v in vs)]
    replication = read(paths["profiles"], usecols=metadata + ["cell_type"])
    replication = replication[replication.cell_type.isin(eligible[eligible >= 20].index)]
    if replication.duplicated(UNIT + ["cell_type"]).any():
        raise ValueError("Duplicated held-out donor profile")
    rpobs = replication[metadata].drop_duplicates().reset_index(drop=True)
    if rpobs.duplicated(UNIT).any():
        raise ValueError("Discordant study, arm or adjustment among a donor's cell classes")
    masks = {c: pd.MultiIndex.from_frame(rpobs[UNIT]).isin(
        pd.MultiIndex.from_frame(replication.loc[replication.cell_type == c, UNIT]))
             for c in universe.cell_type.unique()}
    if set(dsobs.species) != {"human", "mouse"} or set(rpobs.species) != {"human", "mouse"}:
        raise ValueError("Both species are required in both splits")
    if set(zip(dsobs.species, dsobs.donor_id)) & set(zip(rpobs.species, rpobs.donor_id)):
        raise ValueError("Donors overlap the discovery and replication split")
    return paths, index, dsobs, values, rpobs, masks, cov, rep_cov


def nuisance(obs, values, columns, cov):
    """HC2 leverage-adjusted donor residuals, retaining cross-class/pathway pairing."""
    residual = np.zeros_like(values)
    weights = {}
    for c, cols in columns.items():
        finite = np.isfinite(values[:, cols])
        if not (finite == finite[:, :1]).all():
            raise ValueError("Inconsistent pathway availability within a donor/cell class")
        design = active_design(obs, finite[:, 0], cov)
        x = design.matrix
        hat = x @ np.linalg.pinv(x)
        err = (np.eye(len(hat)) - hat) @ values[np.ix_(design.rows, cols)]
        # A leverage-one donor cannot identify residual variance; its contribution is zero.
        leverage = 1 - np.diag(hat)
        err = np.divide(err, np.sqrt(np.maximum(leverage, 1e-10))[:, None],
                        out=np.zeros_like(err), where=leverage[:, None] > 1e-8)
        df = (leverage > 1e-8).sum()
        if df < 2:
            raise ValueError(f"No residual nuisance support for {c}")
        residual[np.ix_(design.rows, cols)] = err / np.sqrt(df)
        weights[c] = weight_vector(obs, finite[:, 0], cov)
    scale = np.linalg.norm(residual, axis=0)
    if (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError("Discovery cannot estimate a nonzero residual variance for all targets")
    return residual, scale, weights


def weight_bank(obs, masks, cov, draws, seed):
    """Recover the exact fitted bootstrap linear contrasts once for a fixed design."""
    rng = np.random.default_rng(seed)
    groups = _bootstrap_strata(obs, {s:cov for s in obs.species.unique()})
    bank = {c: np.full((draws+1, len(obs)), np.nan) for c in masks}
    failures = Counter()
    # Classes with identical donor support have identical bootstrap OLS weights.
    shared = {}
    for c, m in masks.items():
        shared.setdefault(m.tobytes(), []).append(c)
    for b in range(draws+1):
        sample = np.arange(len(obs)) if b == 0 else np.concatenate([
            rng.choice(ids, len(ids), replace=True) for ids in groups])
        rows = obs.iloc[sample].reset_index(drop=True).copy()
        rows["donor_id"] = np.arange(len(sample))
        for block in shared.values():
            try:
                w = weight_vector(rows, masks[block[0]][sample], cov)
            except UnsupportedDesign as err:
                if b == 0:
                    raise
                failures[str(err)] += 1
                continue
            combined = np.bincount(sample, weights=w, minlength=len(obs))
            for c in block:
                bank[c][b] = combined
    return bank, dict(failures)


def noise(rng, n, residual, scale):
    # A 15% diagonal shrinkage remains positive definite for small discovery arms.
    return (np.sqrt(.85) * (rng.standard_normal((n, len(residual))) @ residual)
            + np.sqrt(.15) * rng.standard_normal((n, len(scale))) * scale)


def standardize_rank(values, axis=-1):
    ranks = rankdata(values, axis=axis, method="average")
    centered = ranks - ranks.mean(axis=axis, keepdims=True)
    norm = np.linalg.norm(centered, axis=axis, keepdims=True)
    return np.divide(centered, norm, out=np.full_like(centered, np.nan), where=norm > 0)


def worse(p, drop, rng):
    """Worsen a permutation's population Spearman by a known amount via inversions."""
    n = len(p)
    q = p.copy()
    i, j = np.triu_indices(n, k=1)
    denom = n*(n*n-1)
    loss = 0.
    for _ in range(n*n):
        if loss >= drop - .002:
            break
        cost = 12. * (j-i) * (q[j]-q[i]) / denom
        possible = np.flatnonzero(cost > 0)
        if not len(possible):
            break
        within = possible[cost[possible] <= drop-loss+.002]
        k = rng.choice(within) if len(within) else possible[np.argmin(cost[possible])]
        a, b = i[k], j[k]
        loss += cost[k]
        q[a], q[b] = q[b], q[a]
    return q


def priorities(pred, oracle, scenario, rng):
    """Generate distinguishable priority lists; p and inverse(p) have equal Spearman to 1..n."""
    order = np.argsort(oracle, kind="stable")
    p = np.argsort(np.argsort(pred[order], kind="stable"), kind="stable")
    inv = np.argsort(p)
    sym = len(p)-1-p[::-1]
    base = [p, inv, sym, np.argsort(sym)]
    if scenario == "one_tied":
        base[2:] = [worse(sym, .20, rng), worse(base[3], .25, rng)]
    elif scenario.startswith("advantage") or scenario == "human_mean_only":
        loss = .15 if scenario == "human_mean_only" else int(scenario.split("_")[1])/100
        base[1:] = [worse(q, loss, rng) for q in base[1:]]
    result = np.empty((len(p), 4))
    result[order] = np.asarray(base).T
    return standardize_rank(result, axis=0)


def prepare(directory, draws, seed):
    paths, index, dobs, values, robs, masks, dcov, rcov = get_inputs(directory)
    cells = index.get_level_values("cell_type")
    cols = {c: np.flatnonzero(cells == c) for c in cells.unique()}
    data = {}
    failures = {}
    support = []
    for s, name in enumerate(("human", "mouse")):
        d = dobs.species.eq(name).to_numpy()
        r = robs.species.eq(name).to_numpy()
        ds = dobs.loc[d].reset_index(drop=True)
        rs = robs.loc[r].reset_index(drop=True)
        resid, scales, dw = nuisance(ds, values[d], cols, dcov[name])
        bank, failures[name] = weight_bank(rs, {c: m[r] for c, m in masks.items()}, rcov[name],
                                            draws, np.random.SeedSequence([seed, s, 701]))
        for c, ids in cols.items():
            for split, metadata, keep in (("discovery", ds, np.isfinite(values[d, ids[0]])),
                                          ("replication", rs, masks[c][r])):
                for (study, arm), size in metadata.loc[keep].groupby(["study", "condition"]).size().items():
                    support.append((split, name, study, c, int(arm), int(size)))
        data[name] = (resid, scales, dw, bank, ds.condition.to_numpy(), rs.condition.to_numpy())
    good = np.logical_and.reduce([np.isfinite(b).all(axis=1) for m in data.values() for b in m[3].values()])
    if not good[0]:
        raise ValueError("Primary point design is inestimable")
    for m in data.values():
        for c, b in m[3].items():
            m[3][c] = b[good]
    return (data, cols, len(index), draws), paths, failures, support, int(good[1:].sum())


def simulate_once(state, scenario, rng):
    data, cols, n, draws = state
    flat = scenario in ("shared_response", "composition_only")
    order_key = rng.uniform(.02, .9, n)
    sign = rng.choice([-1., 1.], n)
    signed_gap = np.zeros(n) if flat else order_key * sign
    common = np.zeros(n) if scenario in ("composition_only", "human_mean_only") else rng.normal(0, .22, n)
    shifted = {"human": common + signed_gap/2, "mouse": common - signed_gap/2}
    if scenario == "human_mean_only":
        shifted = {"human": signed_gap, "mouse": np.zeros(n)}
    # Cell composition shifts alone do not change a within-class target. Vary class
    # weights across arms, and check the induced whole-tissue mixture shift separately.
    mix_change = np.nan
    if scenario == "composition_only" and len(cols) >= 2:
        baseline = np.linspace(1., 2., len(cols))
        mix_change = float((rng.dirichlet(np.ones(len(cols))) - rng.dirichlet(np.ones(len(cols)))) @ baseline)
    prediction = {c: np.zeros(len(v)) for c, v in cols.items()}
    target = {}
    for s, name in enumerate(("human", "mouse")):
        resid, scales, dw, bank, d_arm, r_arm = data[name]
        direction = 1 - 2*s
        ds_noise = noise(rng, len(d_arm), resid, scales)
        rp_noise = noise(rng, len(r_arm), resid, scales)
        if scenario == "equal_heteroscedastic":
            ds_noise *= np.where(d_arm == 1, 1.8, .75)[:, None]
            rp_noise *= np.where(r_arm == 1, 1.8, .75)[:, None]
        ds_val = d_arm[:, None] * shifted[name] + ds_noise
        rp_val = r_arm[:, None] * shifted[name] + rp_noise
        for c, idx in cols.items():
            prediction[c] += direction * (dw[c] @ ds_val[:, idx])
            change = direction * (bank[c] @ rp_val[:, idx])
            if s == 0:
                target[c] = change
            else:
                target[c] += change
    true_delta = np.zeros(3)
    estimate = np.zeros((next(iter(target.values())).shape[0], 3))
    correct = 0
    sq = 0.
    null_bias = 0.
    for c, ids in cols.items():
        scores = priorities(abs(prediction[c]), order_key[ids], scenario, rng)
        dif = scores[:, [0]] - scores[:, 1:]
        estimate += standardize_rank(abs(target[c]), axis=1) @ dif / len(cols)
        if not flat:
            true_delta += standardize_rank(abs(signed_gap[ids])) @ dif / len(cols)
        correct += np.count_nonzero(np.sign(target[c][0]) == np.sign(signed_gap[ids]))
        errors = target[c][0] - signed_gap[ids]
        sq += errors @ errors
        null_bias += errors.sum()
    valid = np.isfinite(estimate[1:]).all(axis=1)
    if np.count_nonzero(valid) >= max(200, .9*draws):
        ci = np.quantile(estimate[1:][valid], [.05/6, 1-.05/6], axis=0)
    else:
        ci = np.full((2, 3), np.nan)
    # Floating point roundoff in mathematically tied population correlations.
    true_delta[abs(true_delta) < 1e-10] = 0.
    if flat:
        true_delta[:] = np.nan
    return [int(valid.sum()), int(np.isfinite(ci).all()), int((ci[0] > 0).all()),
            np.nan if flat else correct/n, np.sqrt(sq/n), null_bias/n, mix_change,
            *true_delta, *estimate[0], *ci[0], *ci[1]]


def batch(job):
    scenario, start, end, seed = job
    return [[scenario, k, *simulate_once(_STATE, scenario, np.random.default_rng(
        np.random.SeedSequence([seed, SCENARIOS.index(scenario), k, 55])))] for k in range(start, end)]


def aggregate(frame):
    records = []
    for scenario, scenario_df in frame.groupby("scenario", sort=False):
        point = scenario_df[scenario_df.interval_available == 1]
        wins, total, valid = int(point.overall_win.sum()), len(scenario_df), len(point)
        low, high, upper = cp(wins, valid)
        row = dict(scenario=scenario, trials=total, estimable=valid, overall_wins=wins,
                   win_rate=wins/valid if valid else np.nan, win_rate_lo=low, win_rate_hi=high,
                   win_rate_one_sided_upper95=upper, mean_signed_gap_bias=scenario_df.signed_gap_bias.mean(),
                   mean_signed_gap_rmse=scenario_df.signed_gap_rmse.mean(),
                   mean_direction_accuracy=scenario_df.direction_accuracy.mean(),
                   mean_absolute_mixture_change=scenario_df.mixture_change.abs().mean())
        covers = []
        for i in range(3):
            truth = point[f"truth_{i}"]
            row[f"mean_true_delta_{i}"] = scenario_df[f"truth_{i}"].mean()
            if len(truth) and truth.notna().all():
                cover = (point[f"lo_{i}"] <= truth) & (truth <= point[f"hi_{i}"])
                row[f"coverage_{i}"] = cover.mean()
                covers.append(cover)
        if len(covers) == 3:
            covered = int(np.logical_and.reduce(covers).sum())
            row.update(simultaneous_coverage=covered/valid, coverage_lo=cp(covered, valid)[0],
                       coverage_hi=cp(covered, valid)[1])
        records.append(row)
    return pd.DataFrame(records)


def simulate(args):
    global _STATE
    directory = args.root/"analysis/design"
    output = args.output or args.root/"analysis/calibration"
    output.mkdir(exist_ok=True, parents=True)
    if (output/"summary.json").exists():
        raise FileExistsError("Calibration output already frozen")
    _STATE, paths, failures, support, valid = prepare(directory, args.draws, args.seed)
    hashes = {str(v): checksum(v) for v in paths.values()}
    support_table = pd.DataFrame(support, columns=["split","species","study","cell_type","condition","donors"])
    atomic_table(support_table, output/"donor_support.tsv")
    methods = list(METHODS[1:])
    names = ["scenario","run","valid_draws","interval_available","overall_win","direction_accuracy",
             "signed_gap_rmse","signed_gap_bias","mixture_change"] + [
                 f"{prefix}_{i}" for prefix in ("truth","point","lo","hi") for i in range(3)]
    jobs = [(case, start, min(start+32, args.repeats), args.seed)
            for case in SCENARIOS for start in range(0, args.repeats, 32)]
    result = []
    print(f"Pre-unblinding design: {valid}/{args.draws} supported bootstrap draws. Starting {len(jobs)} batches.", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as workers:
        for part in workers.map(batch, jobs):
            result.extend(part)
            if part[-1][1] == args.repeats-1:
                print("Finished", part[-1][0], flush=True)
    frame = pd.DataFrame(result, columns=names)
    report = aggregate(frame)
    if any(checksum(path) != hashes[str(path)] for path in paths.values()):
        raise ValueError("Calibration inputs changed during simulation")
    atomic_table(frame, output/"simulations.tsv")
    atomic_table(report, output/"scenarios.tsv")
    defined_nulls = report.scenario.isin(["equal_accuracy","equal_heteroscedastic","one_tied"])
    flat_nulls = report.scenario.isin(["shared_response","composition_only"])
    estimable = (report.estimable >= .9*args.repeats).all()
    production = args.repeats >= 2000 and args.draws >= 2000
    # Reject nominal simultaneous coverage if its exact MC interval lies below .95.
    coverage = report.get("coverage_hi", pd.Series(np.nan, index=report.index))
    coverage_ok = (coverage[~flat_nulls] >= .95).all()
    rate_ok = (report.loc[defined_nulls | flat_nulls,"win_rate_one_sided_upper95"] <= .06).all()
    passed = bool(estimable and production and coverage_ok and rate_ok)
    write_json(dict(completed=True, primary_calibration_pass=passed, passed=passed, trials_per_scenario=args.repeats,
        bootstrap_draws=args.draws, design_valid_draws=valid, seed=args.seed, inputs_sha256=hashes,
        source_sha256=checksum(Path(__file__)), comparator_column_order=methods, design_failures=failures,
        scenarios=list(SCENARIOS), estimability_pass=bool(estimable), false_win_upper_bound_pass=bool(rate_ok),
        simultaneous_coverage_pass=bool(coverage_ok), production_draw_counts=production,
        secondary_panel_status="assessed_separately_outside_ranking_simulation",
        covariance="HC2 discovery residual factors covering all targets jointly; 15% diagonal shrinkage. Heteroscedastic stress multiplies case SD by 1.8 and control by 0.75.",
        estimand="Accuracy against the population absolute species difference, conditional on synthetic discovery priorities; frozen rankings have full coverage. Actual native method sample behavior is evaluated separately.",
        model="Independent Gaussian donor innovations in discovery and replication with a common residual covariance estimated within discovery species. No held-out expression used. Class-level nuisance retains correlations induced by genes and shared donors; no individual genes are independently regenerated.",
        intervals="Same stratified donor bootstrap percentile intervals, joint design-validity rule and Bonferroni correction as ranking evaluator. A fixed Monte Carlo bootstrap count bank is shared across independent synthetic datasets.",
        null_targets="Flat shared/composition scenarios have undefined population Spearman; report false prioritization only. Equal and one-tied controls have known population Spearman differences.",
        power="See advantage_005/015/030 in scenarios.tsv, including achieved population gaps and Monte Carlo intervals.",
        scope="Complete rankings. Calibration does not establish behavior under undocumented abstentions or different donor support.",
        composition="Weights of cell classes change, within-class means are invariant. Mixture check requires at least two registered classes."
    ), output/"summary.json")
    print(f"Finished calibration, pass={passed}.", flush=True)


def diagnostics(args):
    """Common donor-label permutations within recorded exchangeability blocks, plus single-unit deletion."""
    import math
    root = args.root
    d = root/"analysis/design"
    paths = [d/"discovery_design.json", d/"replication_universe.tsv",
             root/"analysis/discovery/scores.tsv", root/"analysis/replication/external_pathways.tsv"]
    if (d/"design.lock.json").exists():
        prediction_lock = root/"analysis/discovery/prediction-lock.sha256"
        frozen_scores = [v.split(maxsplit=1)[0] for v in prediction_lock.read_text().splitlines()
                         if Path(v.split(maxsplit=1)[1].lstrip("*")).name == paths[2].name]
        if frozen_scores != [checksum(paths[2])]:
            raise ValueError("Discovery predictions differ from the pre-unblinding lock")
        calibration = json.loads((root/"analysis/calibration/summary.json").read_text())
        if calibration.get("completed") is not True:
            raise ValueError("Pre-unblinding calibration is incomplete")
    out = args.output or root/"analysis/replication/donor_diagnostics"
    out.mkdir(exist_ok=True, parents=True)
    if (out/"summary.json").exists():
        raise FileExistsError("Completed diagnostics already exist")
    cov = json.loads(paths[0].read_text())["replication_covariates"]
    index = pd.MultiIndex.from_frame(read(paths[1])[KEY])
    frozen = read(paths[2])
    matrix = frozen.pivot(index=KEY, columns="method", values="score").reindex(index=index, columns=METHODS)
    scores = matrix.to_numpy()
    obs, values = _donor_matrix(read(paths[3]), index, cov)
    cells = index.get_level_values("cell_type").to_numpy()
    point = _external(obs, values, cov)
    truth = abs(point.human_effect-point.mouse_effect).to_numpy()
    classes = [c for c in pd.unique(cells) if np.sum((cells == c) & np.isfinite(truth)) >= 20]
    if not classes:
        raise ValueError("No supported observed primary cell class")
    available = np.isin(cells, classes) & np.isfinite(truth)
    blocks = {c: np.flatnonzero((cells == c) & available) for c in classes}
    # Linear contrasts require the same donor support for each target in a class.
    for c, fi in blocks.items():
        finites = np.isfinite(values[:, fi])
        if not (finites == finites[:, [0]]).all():
            raise ValueError(f"Target-specific donor support in {c}; cannot use common design")
    ranked = {}
    for c, cols in blocks.items():
        ranked[c] = np.full((len(cols), 4), np.nan)
        for j in range(4):
            x = scores[cols,j]
            measurable = np.isfinite(x)
            if measurable.sum() < 2 or np.ptp(x[measurable]) == 0:
                continue
            r = np.zeros(len(x))
            r[measurable] = rankdata(x[measurable])
            ranked[c][:,j] = standardize_rank(r)

    def accuracy(target):
        correlations = [standardize_rank(abs(target[cols])) @ ranked[c] for c, cols in blocks.items()]
        return np.mean(correlations, axis=0)

    observed = accuracy(truth)
    native = _ranking(scores, truth, cells, 20)
    native = native.pivot(index="cell_type", columns="method", values="rho").loc[classes,list(METHODS)]
    if not np.allclose(observed, native.mean(skipna=False), equal_nan=True):
        raise RuntimeError("Donor diagnostic ranking disagrees with the primary evaluator")

    def evaluate_rows(frame, expr):
        contrast = np.zeros(len(index))
        for k, species in enumerate(("human","mouse")):
            keep = frame.species.eq(species).to_numpy()
            rows = frame.loc[keep].reset_index(drop=True)
            x = expr[keep]
            for ids in blocks.values():
                retained = np.isfinite(x[:,ids[0]])
                try:
                    w = weight_vector(rows, retained, cov[species])
                except UnsupportedDesign as exc:
                    return None, str(exc)
                contrast[ids] += (1-2*k) * (w[retained] @ x[retained][:,ids])
        return accuracy(contrast), "supported"

    tested, reason = evaluate_rows(obs, values)
    if tested is None or not np.allclose(tested, observed, equal_nan=True):
        raise RuntimeError(f"Point transfer disagrees with primary evaluator: {reason}")
    def contrasts(r):
        return np.r_[r, r[0]-r[1:]] if r is not None else np.full(7, np.nan)

    metric_cols = list(METHODS) + [f"scDECODE_minus_{m}" for m in METHODS[1:]]
    observed = contrasts(observed)
    influence = []
    for i in range(len(obs)):
        kept = np.arange(len(obs)) != i
        r, status = evaluate_rows(obs.loc[kept].reset_index(drop=True), values[kept])
        influence.append([*obs.iloc[i][["species","study","donor_id","condition"]],status,
                          *contrasts(r),*(contrasts(r)-observed)])
    atomic_table(pd.DataFrame(influence, columns=["species","study","donor_id","condition","status",
                  *metric_cols, *["change_"+m for m in metric_cols]]), out/"leave_one_donor_out.tsv")
    strata, rows = [], []
    for name, meta in obs.groupby("species", sort=True):
        fields = ["study", *cov[name]]
        for col in cov[name]:
            if pd.api.types.is_numeric_dtype(meta[col]) and meta[col].nunique() > 4:
                raise ValueError(f"Permutation blocking for continuous {col} requires a registered exchangeability design")
        if meta[fields].isna().any().any():
            raise ValueError(f"Missing permutation block for {name}")
        for key, group in meta.groupby(fields, sort=True):
            ids = group.index.to_numpy()
            strata.append(ids)
            count = int(group.condition.sum())
            rows.append(dict(species=name, fields=",".join(fields), levels=str(key),
                             total=len(group), cases=count, assignments=math.comb(len(group),count)))
    atomic_table(pd.DataFrame(rows), out/"permutation_strata.tsv")
    assignment_count = math.prod(r["assignments"] for r in rows)
    rng = np.random.default_rng(args.seed)
    original = obs.condition.to_numpy(copy=True)
    seen = {original.tobytes()}
    records = []
    attempts = 0
    wanted = min(assignment_count-1, args.permutations)
    while len(records) < wanted:
        attempts += 1
        if attempts > max(500, 100*wanted):
            raise RuntimeError("Could not sample the requested distinct donor assignments")
        shuffled = original.copy()
        for ids in strata:
            shuffled[ids] = rng.permutation(original[ids])
        key = shuffled.tobytes()
        if key in seen:
            continue
        seen.add(key)
        r, status = evaluate_rows(obs.assign(condition=shuffled), values)
        records.append([len(records)+1, status, *contrasts(r)])
    perm = pd.DataFrame(records, columns=["draw","status",*metric_cols])
    atomic_table(perm, out/"blocked_permutation.tsv")
    results = []
    for m, val in zip(metric_cols, observed):
        valid = perm[m].dropna()
        p = (1+int((valid >= val).sum()))/(1+len(valid)) if len(valid) and np.isfinite(val) else np.nan
        results.append([m,val,len(valid),p])
    atomic_table(pd.DataFrame(results, columns=["metric","observed","valid_null_assignments","upper_tail_p"]),
                 out/"permutation_summary.tsv")
    write_json(dict(completed=True, seed=args.seed, null_draws=len(records),
                    possible_assignments_including_observed=assignment_count,
                    source_sha256=checksum(Path(__file__)), inputs_sha256={str(p):checksum(p) for p in paths},
                    assumption="Biological units exchangeable within species, study and registered covariate blocks under the label null. Observational human labels and unmeasured batch or tag effects limit this diagnostic.",
                    interval_scope="Unadjusted descriptive upper-tail diagnostic conditional on estimable assignments, separate from the three superiority intervals.",
                    leave_one_out_rule="Fixed primary targets and cell classes. An unsupported deletion is individually recorded; no lower donor threshold."),
               out/"summary.json")


def selfcheck():
    """Fast synthetic reference check for bootstrap, ranks, known nulls, and arm dependence."""
    rng = np.random.default_rng(77)
    obs = pd.DataFrame({"donor_id":["d"+str(i) for i in range(40)], "study":["a"]*20+["b"]*20,
                        "species":["human"]*20+["mouse"]*20, "condition":[0,1]*20,
                        "site":(["x","x","y","y"]*10)})
    x = rng.normal(size=(len(obs), 43))
    truth = _external(obs, x, {"human":["site"],"mouse":[]})
    gap = np.zeros(43)
    for k, name in enumerate(("human","mouse")):
        mask = obs.species == name
        sample = obs[mask].reset_index(drop=True)
        bv, _ = weight_bank(sample, {"c":np.ones(len(sample), bool)}, ["site"] if k==0 else [], 10, 81+k)
        gap += (1-2*k) * (bv["c"][0] @ x[mask])
    if not np.allclose(gap, truth.human_effect - truth.mouse_effect):
        raise RuntimeError("Bootstrap point weight estimator differs from the production estimator")
    pred, truth = abs(gap), abs(rng.normal(size=43))
    null = priorities(pred, truth, "equal_accuracy", rng)
    accuracy = standardize_rank(truth) @ null
    if np.ptp(accuracy) > 1e-10:
        raise RuntimeError("Equal-accuracy scenario failed")
    for tag, tol in [("one_tied",.19),("advantage_005",.045),("advantage_030",.295)]:
        rank = priorities(pred, truth, tag, rng)
        delta = standardize_rank(truth) @ (rank[:,[0]] - rank[:,1:])
        if tag == "one_tied" and abs(delta[0]) > 1e-10:
            raise RuntimeError("Tied-comparator construction failed")
        if min(delta[1:]) < tol:
            raise RuntimeError("Advantage construction failed")
    print("Validated linear donor weights, rank contrasts, equal-accuracy controls and planted advantages.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    s = subs.add_parser("simulate")
    d = subs.add_parser("diagnostics")
    subs.add_parser("selfcheck")
    for parser in (s, d):
        parser.add_argument("root",type=Path)
        parser.add_argument("--output",type=Path)
        parser.add_argument("--seed",type=int,default=42)
    s.add_argument("--repeats",type=int,default=2000)
    s.add_argument("--draws",type=int,default=2000)
    s.add_argument("--workers",type=int,default=4)
    d.add_argument("--permutations",type=int,default=2000)
    a = p.parse_args()
    if a.command == "simulate":
        if a.repeats < 1 or a.draws < 200 or a.workers < 1:
            p.error("At least one simulation, 200 bootstrap draws and one worker are required")
        simulate(a)
    elif a.command == "diagnostics":
        diagnostics(a)
    else:
        selfcheck()
