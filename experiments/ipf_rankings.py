"""Freeze discovery scores and evaluate external IPF pathway rankings.

All inputs are tab-separated. Run from the repository root with
`python -m experiments.ipf_rankings score --help` or `evaluate --help`.
Use separate jobs for discovery and replication; lock the discovery scores first.

--universe: one row per eligible cell_type,pathway from the blinded support audit.
--weights: pathway,gene,weight; optionally include cell_type for class-specific
    mapping. Weights are the frozen 1/k for ALL retained members of each set.
--effects: method,cell_type,gene,human,mouse; signed discovery disease minus
    control effects from the native scDECODE mean response or direct pseudobulk.
    Method names are scDECODE and pseudobulk. Use one state per matched class.
--native: method,cell_type,pathway,value; CAMO d_score or singIST cell-type
    recapitulation IN PERCENT. Optional reason gives the cause of abstention.
    Supply CAMO's native c_score in the concordance column for conserved rankings.
--scores: output of score. An absent score is an abstention.
--donors: species,study,donor_id,condition,cell_type,pathway,value and optional
    covariates. A replication value is a donor/cell-class average across the
    frozen genes of log2(1 + 1e6 * summed counts / full pseudobulk library size).
    Filter cell and donor support before producing this table. Collapse technical
    replicates. Species are human and mouse, and conditions are 0 and 1.
    The IPF cohorts use distinct donors in each arm. Evaluate sensitivity cohorts
    separately; exclude reused donors from any independent combined inference.

Intervals condition on frozen discovery scores. Descriptive intervals and the
numerical lower-bound criterion alone do not establish calibrated superiority.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

from scdecode.benchmarks import _clustered_effect
from scdecode.estimate import UnsupportedDesign

KEY = ["cell_type", "pathway"]
METHODS = ("scDECODE", "CAMO", "singIST", "pseudobulk")


def _unique(frame, keys):
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate keys: {keys}")


def _universe(frame):
    _unique(frame, KEY)
    if frame.empty:
        raise ValueError("Empty registered universe.")
    return pd.MultiIndex.from_frame(frame[KEY])


def _numeric(values):
    numeric = pd.to_numeric(values, errors="raise").astype(float)
    if np.isinf(numeric).any():
        raise ValueError("Infinite inputs are invalid. Record undefined values as missing.")
    return numeric


def native_readouts(universe, weights, camo_by_cell, singist):
    """Convert pinned NativeBenchmark objects to registered values, including failures."""
    _universe(universe)
    size_keys = KEY if "cell_type" in weights else ["pathway"]
    sizes = weights.groupby(size_keys).gene.nunique()
    singer = singist.tables.get("celltype", pd.DataFrame())
    if not singer.empty:
        _unique(singer, ["celltype", "pathway"])
        singer = singer.set_index(["celltype", "pathway"])
    rows = []
    for cell, path in universe[KEY].itertuples(index=False, name=None):
        run = camo_by_cell.get(cell)
        camo = None if run is None else run.tables.get("scores")
        c = d = np.nan
        reason = "not_run" if run is None else (run.message or run.status)
        if camo is not None:
            member = camo.loc[camo.target.eq(path)]
            if len(member) == 1:
                record = member.iloc[0]
                key = (cell, path) if "cell_type" in weights else path
                if record.n_genes == sizes.loc[key]:
                    c, d = record.c_score, record.d_score
                else:
                    reason = "incomplete_registered_CAMO_gene_set"
        rows.append(("CAMO", cell, path, d, c, reason))
        recap = np.nan
        reason = singist.message or singist.status
        if not singer.empty and (cell, path) in singer.index:
            recap = singer.loc[(cell, path), "recapitulation"]
            if not np.isfinite(recap):
                reason = "undefined_cell_type_recapitulation"
        rows.append(("singIST", cell, path, recap, np.nan, reason))
    return pd.DataFrame(rows, columns=["method", *KEY, "value", "concordance", "reason"])


def discovery_scores(universe, weights, effects, native=None):
    """Apply registered adapters, retaining unscored targets and signed estimates."""
    index = _universe(universe)
    by_cell = "cell_type" in weights
    weight_keys = KEY if by_cell else ["pathway"]
    _unique(weights, [*weight_keys, "gene"])
    weights = weights.assign(weight=_numeric(weights.weight))
    for _, group in weights.groupby(weight_keys, sort=False):
        if not np.allclose(group.weight, 1 / len(group), rtol=1e-6, atol=0):
            raise ValueError("Registered Hallmark readout requires equal weights summing to one.")
    registry = weights.groupby(weight_keys[0] if len(weight_keys) == 1 else weight_keys, sort=False)
    _unique(effects, ["method", "cell_type", "gene"])
    if not set(effects.method) <= {"scDECODE", "pseudobulk"}:
        raise ValueError("Unrecognized gene-effect method.")
    effects = effects.assign(human=_numeric(effects.human), mouse=_numeric(effects.mouse))
    signed = {key: block.set_index("gene")[["human", "mouse"]]
              for key, block in effects.groupby(["method", "cell_type"], sort=False)}
    if native is None:
        native = pd.DataFrame(columns=["method", *KEY, "value"])
    _unique(native, ["method", *KEY])
    if not set(native.method) <= {"CAMO", "singIST"}:
        raise ValueError("Unrecognized native method.")
    native = native.assign(value=_numeric(native.value)).set_index(["method", *KEY])
    rows = []
    for cell, path in index:
        member_key = (cell, path) if by_cell else path
        if member_key not in registry.groups:
            raise ValueError(f"No registered genes for {member_key}.")
        members = registry.get_group(member_key).set_index("gene").weight
        for method in METHODS:
            row = dict(method=method, cell_type=cell, pathway=path, score=np.nan,
                       human=np.nan, mouse=np.nan, native_value=np.nan, concordance=np.nan,
                       status="missing_method_output")
            if method in {"scDECODE", "pseudobulk"}:
                changes = signed.get((method, cell))
                if changes is not None:
                    values = changes.reindex(members.index)
                    if values.isna().any().any():
                        row["status"] = "incomplete_registered_gene_effects"
                    else:
                        human, mouse = members.to_numpy() @ values.to_numpy()
                        row.update(human=human, mouse=mouse, score=abs(human-mouse), status="scored")
                        row["concordance"] = -row["score"]
            elif (method, cell, path) in native.index:
                record = native.loc[(method, cell, path)]
                value = record.value
                if pd.notna(value):
                    row.update(score=value if method == "CAMO" else abs(value-100.0),
                               native_value=value, status="scored")
                    row["concordance"] = record.get("concordance", np.nan) if method == "CAMO" else -row["score"]
                elif pd.notna(record.get("reason")):
                    row["status"] = record.reason
            rows.append(row)
    return pd.DataFrame(rows)


def _donor_matrix(donors, index, covariates):
    unit = ["species", "donor_id"]
    metadata = ["species", "donor_id", "study", "condition", *dict.fromkeys(
        c for cols in covariates.values() for c in cols)]
    _unique(donors, [*unit, *KEY])
    if set(donors.species) != {"human", "mouse"} or set(donors.condition) != {0, 1}:
        raise ValueError("Expected human/mouse and binary condition.")
    if donors[["species", "donor_id", "study", "condition"]].isna().any().any():
        raise ValueError("Missing required replication unit metadata.")
    obs = donors[metadata].drop_duplicates().reset_index(drop=True)
    _unique(obs, unit)
    donors = donors.assign(value=_numeric(donors.value))
    values = donors.pivot(index=unit, columns=KEY, values="value")
    values = values.reindex(index=pd.MultiIndex.from_frame(obs[unit]), columns=index)
    return obs, values.to_numpy(dtype=float)


def _external(obs, values, covariates):
    """Fit pathways with the same donor availability jointly in the existing OLS model."""
    n_targets = values.shape[1]
    result = {}
    for species in ("human", "mouse"):
        keep = obs.species.eq(species).to_numpy()
        metadata = obs.loc[keep].reset_index(drop=True)
        expr = values[keep]
        columns_by_mask = {}
        for j, mask in enumerate(np.isfinite(expr).T):
            columns_by_mask.setdefault(mask.tobytes(), []).append(j)
        records = {k: np.full(n_targets, np.nan) for k in ("effect", "variance", "df", "control", "disease")}
        statuses = np.full(n_targets, "unsupported", dtype=object)
        for packed, cols in columns_by_mask.items():
            mask = np.frombuffer(packed, dtype=bool)
            observed = metadata.loc[mask].reset_index(drop=True)
            try:
                effect, variance, df, support = _clustered_effect(
                    expr[mask][:, cols], observed, covariates.get(species, ()), "study", 3)
            except UnsupportedDesign as error:
                statuses[cols] = str(error)
                continue
            for name, data in (("effect", effect), ("variance", variance), ("df", df),
                               ("control", support["control"]), ("disease", support["disease"])):
                records[name][cols] = data
            statuses[cols] = "supported"
        result.update({f"{species}_{key}": data for key, data in records.items()})
        result[f"{species}_status"] = statuses
    return pd.DataFrame(result)


def _truth_table(index, truth):
    result = truth.copy()
    result.index = index
    gap = result.human_effect - result.mouse_effect
    variance = result.human_variance + result.mouse_variance
    result["signed_gap"] = gap
    result["target"] = abs(gap)
    result["noise_corrected_squared_gap"] = gap**2 - variance
    denominator = result.human_variance**2/result.human_df + result.mouse_variance**2/result.mouse_df
    gap_df = (variance**2 / denominator).where(variance != 0, np.inf)
    for name, effect, var, df in (("human", result.human_effect, result.human_variance, result.human_df),
                                  ("mouse", result.mouse_effect, result.mouse_variance, result.mouse_df),
                                  ("gap", gap, variance, gap_df)):
        radius = t.ppf(.975, df) * np.sqrt(var)
        result[f"{name}_lo"] = effect - radius
        result[f"{name}_hi"] = effect + radius
    def negligible(name):
        return result[name+"_lo"].ge(-.10) & result[name+"_hi"].le(.10)
    def up(name, threshold):
        return result[name+"_lo"].gt(threshold)
    def down(name, threshold):
        return result[name+"_hi"].lt(-threshold)
    material = up("gap", .25) | down("gap", .25)
    opposite = (up("human", 0) & down("mouse", 0)) | (down("human", 0) & up("mouse", 0))
    same = (up("human", 0) & up("mouse", 0)) | (down("human", 0) & down("mouse", 0))
    concentrated = ((up("human", .25) | down("human", .25)) & negligible("mouse")) | (
        (up("mouse", .25) | down("mouse", .25)) & negligible("human"))
    result["pattern"] = np.select([gap.isna(), negligible("gap"), material & concentrated,
                                   material & opposite, material & same],
                                  ["unsupported", "similar", "concentrated_in_one_species",
                                   "opposite_direction", "same_direction_unequal"], default="unresolved")
    return result


def _rho(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def _top_decile(a, b):
    """Expected top-k overlap at the decile cutoff, giving ties fractional credit."""
    k = max(1, int(np.ceil(.1 * len(a))))
    def membership(values):
        cutoff = np.partition(values, -k)[-k]
        higher = values > cutoff
        tied = values == cutoff
        return higher + tied.astype(float) * (k - higher.sum()) / tied.sum()
    return float(membership(a) @ membership(b) / k)


def _ranking(scores, target, cells, min_pathways, mode="bottom"):
    """Use identical target rows for the four methods; avoid reward for an all-missing ranking."""
    rows = []
    for cell in pd.unique(cells):
        selected = (cells == cell) & np.isfinite(target)
        if mode == "common":
            selected &= np.isfinite(scores).all(axis=1)
        yt = target[selected]
        for j, method in enumerate(METHODS):
            values = scores[selected, j].copy()
            valid = np.isfinite(values)
            observed = values[valid]
            rho = recovery = np.nan
            if len(yt) >= min_pathways and len(observed) >= 2 and np.ptp(observed) > 0:
                if mode != "common":
                    # Rank finite values first so the sentinel cannot equal an observed value.
                    values[valid] = rankdata(observed)
                    values[~valid] = 0 if mode == "bottom" else len(observed)+1
                rho = _rho(values, yt)
                if np.isfinite(rho):
                    recovery = _top_decile(values, yt)
            rows.append((cell, method, mode, len(yt), valid.sum(), rho, recovery))
    return pd.DataFrame(rows, columns=["cell_type", "method", "placement", "n_targets", "scored", "rho",
                                      "top_decile_recovery"])


def _bootstrap_strata(obs, covariates):
    strata = []
    for species in sorted(obs.species.unique()):
        local = obs[obs.species.eq(species)]
        columns = ["study", "condition"]
        if "collection_site" in covariates.get(species, ()):
            columns.append("collection_site")
        strata.extend(group.index.to_numpy() for _, group in local.groupby(columns, sort=True, dropna=False))
    return strata


def evaluate(universe, frozen, donors, *, draws=2000, seed=42, min_pathways=20, covariates=None):
    if draws < 0 or min_pathways < 2:
        raise ValueError("draws must be nonnegative; min_pathways must be at least two.")
    covariates = covariates or {}
    index = _universe(universe)
    cells = index.get_level_values("cell_type").to_numpy()
    _unique(frozen, ["method", *KEY])
    if not set(frozen.method) <= set(METHODS):
        raise ValueError("Unknown method in frozen file.")
    frozen = frozen.assign(score=_numeric(frozen.score))
    matrix = frozen.pivot(index=KEY, columns="method", values="score").reindex(index=index, columns=METHODS)
    scores = matrix.to_numpy(dtype=float)
    obs, values = _donor_matrix(donors, index, covariates)
    truth = _truth_table(index, _external(obs, values, covariates))
    y = truth.target.to_numpy()
    tables = {mode: _ranking(scores, y, cells, min_pathways, mode) for mode in ("bottom", "top", "common")}
    accuracy = pd.concat(tables.values(), ignore_index=True)
    accuracy["coverage"] = accuracy.scored.div(accuracy.n_targets.where(accuracy.n_targets > 0))
    # Audit coverage on the entire registered universe, even for externally unmeasurable rows.
    registry_coverage = matrix.notna().groupby(level="cell_type").agg("mean").reset_index().melt(
        id_vars="cell_type", var_name="method", value_name="registered_coverage")
    accuracy = accuracy.merge(registry_coverage, on=["cell_type", "method"], validate="many_to_one")
    eligible = tables["bottom"].groupby("cell_type").n_targets.first().ge(min_pathways)
    eligible_cells = eligible.index[eligible]
    def macro(frame):
        grid = frame.pivot(index="cell_type", columns="method", values="rho").reindex(
            index=eligible_cells, columns=METHODS)
        return grid.mean(axis=0, skipna=False)
    averages = {mode: macro(frame) for mode, frame in tables.items()}
    def differences(means):
        return (means["scDECODE"] - means[list(METHODS[1:])]).to_numpy()
    point = differences(averages["bottom"])
    rng = np.random.default_rng(seed)
    strata = _bootstrap_strata(obs, covariates)
    same_target = np.isfinite(y) & np.isin(cells, eligible_cells)
    boot = []
    failures = Counter()
    if np.isfinite(point).any():
        for _ in range(draws):
            sample = np.concatenate([rng.choice(ids, size=len(ids), replace=True) for ids in strata])
            resampled_obs = obs.iloc[sample].reset_index(drop=True).copy()
            resampled_obs["donor_id"] = np.arange(len(sample))
            sampled = _external(resampled_obs, values[sample], covariates)
            sampled_y = abs(sampled.human_effect-sampled.mouse_effect).to_numpy(copy=True)
            if not np.isfinite(sampled_y[same_target]).all():
                failures["lost_registered_target_support"] += 1
                continue
            sampled_y[~same_target] = np.nan
            rep = differences(macro(_ranking(scores, sampled_y, cells, min_pathways)))
            if np.isfinite(rep[np.isfinite(point)]).any():
                boot.append(rep)
            if not np.isfinite(rep[np.isfinite(point)]).all():
                failures["undefined_rank_correlation"] += 1
    else:
        failures["point_accuracy_unavailable"] = draws
    intervals = np.full((2, 3), np.nan)
    samples = np.array(boot).reshape(-1,len(point))
    valid = np.isfinite(samples).sum(axis=0)
    tail = .05 / (2 * len(point))
    for j, n in enumerate(valid):
        if n >= max(200, .9 * draws):
            intervals[:,j] = np.nanquantile(samples[:,j], [tail, 1-tail])
    compare = pd.DataFrame({"comparator": METHODS[1:], "difference": point, "lower": intervals[0],
                            "upper": intervals[1], "valid_draws": valid, "missing_top_difference": differences(averages["top"]),
                            "complete_case_difference": differences(averages["common"])})
    common_agreement = []
    for cell in pd.unique(cells):
        for a, b in combinations(METHODS, 2):
            block = matrix.xs(cell)[[a, b]].dropna()
            common_agreement.append((cell, a, b, len(block), _rho(block[a].to_numpy(), block[b].to_numpy())))
    agreement = pd.DataFrame(common_agreement, columns=["cell_type", "method_a", "method_b", "shared_scores", "rho"])
    conserved_rows = []
    if "concordance" in frozen:
        conserved = frozen.assign(concordance=_numeric(frozen.concordance)).pivot(
            index=KEY, columns="method", values="concordance").reindex(index=index, columns=METHODS)
        measurable = ((truth.human_lo > 0) | (truth.human_hi < 0)) & ((truth.mouse_lo > 0) | (truth.mouse_hi < 0))
        for cell in pd.unique(cells):
            for a, b in combinations(METHODS, 2):
                common = conserved.loc[measurable & (cells == cell), [a, b]].dropna()
                conserved_rows.append((cell, a, b, len(common), _rho(common[a].to_numpy(), common[b].to_numpy())))
    # Report every preselected nomination. Break discovery ties by registry IDs.
    nominations = frozen.loc[frozen.method.eq("scDECODE") & frozen.score.notna()].copy()
    nominations = nominations.sort_values(
        ["score", *KEY], ascending=[False, True, True]).head(3)
    nominations = nominations.merge(truth.reset_index(), how="left", on=KEY, suffixes=("_discovery", "_replication"),
                                    validate="one_to_one")
    if {"human", "mouse"} <= set(nominations):
        nominations["predicted_signed_gap"] = nominations.human - nominations.mouse
        nominations["direction_replicated"] = np.sign(nominations.predicted_signed_gap) == np.sign(nominations.signed_gap)
        nominations.loc[nominations.signed_gap.isna() | nominations.predicted_signed_gap.isna(),
                        "direction_replicated"] = pd.NA
        vh, vm = nominations.human_variance, nominations.mouse_variance
        df = ((vh+vm)**2/(vh**2/nominations.human_df + vm**2/nominations.mouse_df)).where(vh+vm != 0, np.inf)
        radius = t.ppf(1-.05/(2*3), df) * np.sqrt(vh+vm)
        nominations["gap_lower_bonferroni"] = nominations.signed_gap - radius
        nominations["gap_upper_bonferroni"] = nominations.signed_gap + radius
        passes = ((nominations.predicted_signed_gap > 0) & (nominations.gap_lower_bonferroni > .25)) | (
            (nominations.predicted_signed_gap < 0) & (nominations.gap_upper_bonferroni < -.25))
        nominations["directional_material_gap"] = passes.astype("boolean").mask(
            nominations.gap_lower_bonferroni.isna() | nominations.predicted_signed_gap.isna())
    leave_out = []
    for row in obs.index[obs.species.eq("mouse")]:
        keep = np.arange(len(obs)) != row
        lout = _external(obs.loc[keep].reset_index(drop=True), values[keep], covariates)
        local_y = abs(lout.human_effect-lout.mouse_effect).to_numpy(copy=True)
        status = "supported" if same_target.any() and np.isfinite(local_y[same_target]).all() else "lost_target_support"
        local_y[~same_target] = np.nan
        measures = differences(macro(_ranking(scores, local_y, cells, min_pathways))) if status == "supported" else [np.nan]*3
        leave_out.append(dict(donor_id=obs.at[row, "donor_id"], study=obs.at[row, "study"],
                              condition=obs.at[row, "condition"], status=status, **dict(zip(METHODS[1:], measures))))
    pattern_scores = []
    for pattern in truth.pattern.unique():
        if pattern == "unsupported":
            continue
        patterns_y = np.where(truth.pattern.eq(pattern), y, np.nan)
        pattern_scores.append(_ranking(scores, patterns_y, cells, 3).assign(pattern=pattern))
    coverage_pass = bool(len(eligible_cells) and (accuracy.loc[
        accuracy.cell_type.isin(eligible_cells) & accuracy.placement.eq("bottom"),
        ["registered_coverage", "coverage"]] >= .8).all().all())
    summary = {"eligible_cell_types": list(eligible_cells), "registered_targets": len(index),
               "externally_estimable_targets": int(np.isfinite(y).sum()),
               "draws_requested": draws, "draws_valid": int(np.isfinite(samples).all(axis=1).sum()), "invalid_draws": dict(failures),
               "seed": seed, "minimum_pathways": min_pathways, "coverage_pass": coverage_pass,
               "all_three_simultaneous_lower_bounds_positive": bool((intervals[0] > 0).all()),
               "calibration": "not_evaluated_by_this_command",
               "decision": "descriptive_pending_design_specific_calibration",
               "interval_method": "paired replication donor bootstrap, two-sided Bonferroni percentile"}
    if not np.isfinite(point).all():
        summary["decision"] = "inconclusive_four_way_rankings_unavailable"
    elif not coverage_pass or not np.isfinite(intervals).all() or not (intervals[0] > 0).all():
        summary["decision"] = "superiority_criterion_unmet"
    output = {"targets": truth.reset_index(), "accuracy": accuracy, "paired_comparisons": compare,
              "macro_accuracy": pd.DataFrame(averages).rename_axis("method").reset_index(),
              "discovery_agreement": agreement, "nominations": nominations, "leave_one_mouse_out": pd.DataFrame(leave_out),
              "conserved_agreement": pd.DataFrame(conserved_rows, columns=agreement.columns),
              "noise_sensitivity": _ranking(scores, truth.noise_corrected_squared_gap.to_numpy(), cells, min_pathways),
              "pattern_accuracy": pd.concat(pattern_scores, ignore_index=True) if pattern_scores else
              pd.DataFrame(columns=["cell_type", "method", "placement", "n_targets", "scored", "rho",
                                    "top_decile_recovery", "pattern"])}
    return output, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="Freeze method scores from discovery only.")
    test = commands.add_parser("evaluate", help="Evaluate frozen scores on external donor-pathway values.")
    for setup in (score, test):
        setup.add_argument("--universe", required=True, type=Path)
        setup.add_argument("--output", required=True, type=Path)
    score.add_argument("--effects", required=True, type=Path)
    score.add_argument("--weights", required=True, type=Path)
    score.add_argument("--native", type=Path)
    test.add_argument("--scores", required=True, type=Path)
    test.add_argument("--donors", required=True, type=Path)
    test.add_argument("--draws", type=int, default=2000)
    test.add_argument("--seed", type=int, default=42)
    test.add_argument("--min-pathways", type=int, default=20)
    for species in ("human", "mouse"):
        test.add_argument(f"--{species}-covariates", nargs="*", default=[])
    args = parser.parse_args()
    def read(path):
        return pd.read_csv(path, sep="\t", dtype={"donor_id": str, "gene": str})
    universe = read(args.universe)
    if args.command == "score":
        results = discovery_scores(universe, read(args.weights), read(args.effects),
                                   read(args.native) if args.native else None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, sep="\t", index=False)
    else:
        outputs, summary = evaluate(universe, read(args.scores), read(args.donors), draws=args.draws,
                                    seed=args.seed, min_pathways=args.min_pathways,
                                    covariates={"human": args.human_covariates, "mouse": args.mouse_covariates})
        args.output.mkdir(parents=True, exist_ok=True)
        for name, table in outputs.items():
            table.to_csv(args.output / f"{name}.tsv", sep="\t", index=False)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
