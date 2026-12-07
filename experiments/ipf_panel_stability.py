"""Refit the discovery panel selectors on the common donor bootstrap schedule.

python -m experiments.ipf_panel_stability --design analysis/design --discovery analysis/discovery \
  --output analysis/results/panel_stability [--draws 200]

The acquisition split and gene roles are fixed. Every draw repeats candidate
estimation and selection. Native panel readouts must come from the matching
candidate-only draw; an absent native file is recorded as unavailable. No
held-out data or outcome measurements enter this script.
"""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ipf_native import DISCOVERY, write_tsv
from experiments.ipf_panels import CORE, _candidate_fit, _digest, _priority_sets, _support_pair, load_aliquots, roles_schema
from scdecode.benchmarks import _clustered_effect
from scdecode.estimate import UnsupportedDesign
from experiments.panel_selection import panel_frontier


UNIT = ["species", "study", "condition", "donor_id"]
EFFECTS = ["method", "cell_type", "gene", "human", "mouse"]
NATIVE = ["method", "cell_type", "pathway", "value"]


def resampled_rows(obs, copies):
    """Join one shared biological-unit draw to every available observation."""
    src = obs.assign(source_index=np.arange(len(obs))).rename(columns={"donor_id": "source_donor_id"})
    return copies.merge(src, on=["species", "study", "condition", "source_donor_id"], how="inner")


def validate_schedule(schedule, profiles, n):
    expected = profiles[UNIT].drop_duplicates()
    if set(expected.study) != DISCOVERY or expected.duplicated(["species", "donor_id"]).any():
        raise ValueError("Panel stability requires the two registered discovery studies.")
    keys = ["species", "study", "condition"]
    strata = expected.groupby(keys).size().sort_index()
    registered = set(map(tuple, expected[UNIT].to_numpy()))
    if list(sorted(schedule.draw.unique()))[:n] != list(range(1, n+1)):
        raise ValueError("Missing shared discovery bootstrap draw.")
    for _, block in schedule.loc[schedule.draw.le(n)].groupby("draw"):
        source = block[[*keys, "source_donor_id"]]
        if (block.donor_id.duplicated().any() or not set(map(tuple, source.to_numpy())) <= registered
                or not block.groupby(keys).size().sort_index().equals(strata)):
            raise ValueError("Bootstrap units or registered stratum sizes differ.")


def pseudobulk_effects(rows, vals, candidates, types, covariates):
    dfs = []
    for cell in types:
        info = {}
        for species in ("human", "mouse"):
            group = rows.loc[rows.cell_type.eq(cell) & rows.species.eq(species)].reset_index(drop=True)
            if group.empty:
                raise UnsupportedDesign(f"{cell}/{species} absent in this discovery draw")
            info[species] = _clustered_effect(vals[group.profile_index], group, covariates[species], "study", 3)[0]
        dfs.append(pd.DataFrame(dict(gene=candidates, cell_type=cell, method="pseudobulk", **info)))
    return pd.concat(dfs, ignore_index=True)


def select_stability(design, discovery, n, budgets, seed):
    roles = json.loads((design/"roles.json").read_text())
    schema, candidates, _ = roles_schema(roles)
    cov = roles.get("covariates", [])
    members = pd.read_csv(design/"candidate_members.tsv", sep="\t")
    profile = pd.read_csv(design/"discovery_profiles.tsv", sep="\t", dtype={"study":str,"donor_id":str})
    with np.load(design/"discovery_gene_logcpm.npz", allow_pickle=False) as registry:
        gene_index = pd.Index(registry["genes"].astype(str))
        col = gene_index.get_indexer(candidates)
        if np.any(col < 0) or not np.array_equal(profile.profile_index, np.arange(len(profile))):
            raise ValueError("Unregistered candidate or profile position.")
        vals = registry["values"][:,col]
    design_cov = json.loads((design/"discovery_design.json").read_text())["covariates"]
    source = discovery/"native_stability"
    schedule = pd.read_csv(source/"draw_donors.tsv", sep="\t", dtype={"study":str,"donor_id":str,"source_donor_id":str})
    validate_schedule(schedule, profile, n)
    a, _ = _support_pair(load_aliquots(discovery/"panels.h5ad", roles, schema, seed=seed), schema, len(candidates), cov)
    input_units = set(map(tuple, a.obs[UNIT].to_numpy()))
    if not input_units <= set(map(tuple, profile[UNIT].drop_duplicates().to_numpy())):
        raise ValueError("Panel aliquots contain units outside the discovery cohort.")
    original_fit = _candidate_fit(a, schema, candidates, cov)
    supported = original_fit.schema.supported
    empty_native = pd.DataFrame(columns=NATIVE)
    empty_effects = pd.DataFrame(columns=EFFECTS)
    rows = []
    for draw, copies in schedule.loc[schedule.draw.le(n)].groupby("draw", sort=True):
        panel_obs = resampled_rows(a.obs, copies)
        sub = a.take(panel_obs.source_index.to_numpy(), obs=panel_obs[a.obs.columns].reset_index(drop=True))
        errors = {}
        solutions = {}
        try:
            fitted = _candidate_fit(sub, schema, candidates, cov)
            if fitted.schema.supported != supported:
                raise UnsupportedDesign("The discovery-supported molecular state set changed in this draw.")
            solutions = panel_frontier(fitted.primary, budgets, candidate_genes=range(len(candidates)), denominator="molecular")
        except UnsupportedDesign as err:
            errors["scDECODE"] = str(err)
        try:
            effects = pseudobulk_effects(resampled_rows(profile, copies), vals, candidates, schema.types, design_cov)
        except UnsupportedDesign as err:
            effects = empty_effects
            errors["pseudobulk"] = str(err)
        native_path = source/f"draw-{draw:04d}"/"native_panel.tsv"
        native = pd.read_csv(native_path, sep="\t")[NATIVE] if native_path.is_file() else empty_native
        if not native_path.is_file():
            errors.update({m:"candidate-only native fit unavailable for this donor draw" for m in ("CAMO","singIST")})
        ranked = _priority_sets(candidates, schema.types, members, effects, native)
        for k in budgets:
            for method in CORE:
                reason = errors.get(method, "")
                if method == "scDECODE":
                    choice = solutions.get(k)
                    genes = [candidates[i] for i in choice.genes or ()] if choice is not None else []
                    reason = reason or (choice.status if choice is not None else "")
                else:
                    genes = ranked[method][:k]
                    if len(genes) < k and not reason:
                        reason = f"only {len(genes)} candidates have complete registered priorities"
                rows.append(dict(draw=int(draw), method=method, budget=k, status="selected" if len(genes)==k else "unavailable",
                                 reason=reason, genes="|".join(genes) if len(genes)==k else ""))
    return pd.DataFrame(rows), candidates, source/"draw_donors.tsv"


def summaries(rows, candidates):
    metrics, frequency, paired = [], [], []
    def jaccard(a,b):
        return len(a & b)/len(a | b)

    for (method,k), table in rows.groupby(["method","budget"],sort=False):
        panels = [set(x.split("|")) for x in table.loc[table.status.eq("selected"),"genes"]]
        freq = Counter(g for panel in panels for g in panel)
        sim = [jaccard(left,right) for left,right in combinations(panels,2)]
        metrics.append(dict(method=method, budget=k, attempted=len(table), feasible=len(panels),
                            feasible_pairs=len(sim), mean_pairwise_jaccard=np.mean(sim) if sim else None,
                            median_pairwise_jaccard=np.median(sim) if sim else None))
        frequency.extend(dict(method=method, budget=k, gene=g, selected_draws=freq[g], eligible_draws=len(panels),
                              selection_frequency=freq[g]/len(panels) if panels else None) for g in candidates)
    for k, block in rows.loc[rows.status.eq("selected")].groupby("budget"):
        comparison = {name: b.set_index("draw").genes.map(lambda x:set(x.split("|"))).to_dict()
                      for name,b in block.groupby("method")}
        for left,right in combinations(CORE,2):
            a,b = comparison.get(left,{}),comparison.get(right,{})
            common = sorted(set(a) & set(b))
            pairs = list(combinations(common,2))
            ja = [jaccard(a[i],a[j]) for i,j in pairs]
            jb = [jaccard(b[i],b[j]) for i,j in pairs]
            paired.append(dict(budget=k, left=left, right=right, matched_draws=len(common), matched_pairs=len(pairs),
                               left_mean=np.mean(ja) if ja else None, right_mean=np.mean(jb) if jb else None,
                               mean_paired_difference=np.mean(np.subtract(ja,jb)) if ja else None))
    return pd.DataFrame(metrics), pd.DataFrame(frequency), pd.DataFrame(paired)


def refresh_native(design, discovery, output, n, budgets, seed):
    """Reuse the original scDECODE and pseudobulk draws after native arrays finish."""
    previous=json.loads((output/"summary.json").read_text())
    schedule=discovery/"native_stability/draw_donors.tsv"
    if (previous["schedule_sha256"]!=_digest(schedule) or previous["roles_sha256"]!=_digest(design/"roles.json")
            or previous["discovery_sha256"]!=_digest(discovery/"panels.h5ad")
            or previous["draws"]!=n or previous["acquisition_seed"]!=seed):
        raise ValueError("Cached discovery selection inputs and native schedule disagree.")
    rows=pd.read_table(output/"per_draw.tsv",keep_default_na=False)
    if set(rows.budget)!=set(budgets) or set(rows.draw)!=set(range(1,n+1)):
        raise ValueError("Cached draw or budget registry differs.")
    schema,candidates,_=roles_schema(json.loads((design/"roles.json").read_text()))
    members=pd.read_table(design/"candidate_members.tsv")
    empty_effects=pd.DataFrame(columns=EFFECTS)
    for draw in sorted(rows.draw.unique()):
        path=schedule.parent/f"draw-{draw:04d}"/"native_panel.tsv"
        if not path.exists():
            continue
        ranks=_priority_sets(candidates,schema.types,members,empty_effects,pd.read_table(path)[NATIVE])
        for method in ("CAMO","singIST"):
            for k in budgets:
                mask=rows.draw.eq(draw)&rows.method.eq(method)&rows.budget.eq(k)
                if mask.sum()!=1:
                    raise ValueError("Missing or duplicated original native stability record.")
                genes=ranks[method][:k]
                rows.loc[mask,["status","reason","genes"]]=(
                    ["selected","","|".join(genes)] if len(genes)==k else
                    ["unavailable",f"only {len(genes)} candidates have complete registered priorities",""])
    return rows,candidates,schedule


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("design","discovery","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--draws",type=int,default=200)
    p.add_argument("--budgets",type=int,nargs="+",default=[5,10,20])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--refresh-native",action="store_true",
                   help="Update only native selections from completed candidate-only fits on the same donor schedule.")
    cfg = p.parse_args()
    if cfg.draws < 1 or min(cfg.budgets)<1 or len(set(cfg.budgets))!=len(cfg.budgets):
        p.error("unrecognized draws or budgets")
    if cfg.refresh_native:
        rows,candidates,schedule=refresh_native(cfg.design,cfg.discovery,cfg.output,cfg.draws,cfg.budgets,cfg.seed)
    else:
        rows,candidates,schedule=select_stability(cfg.design,cfg.discovery,cfg.draws,cfg.budgets,cfg.seed)
    metrics,frequency,paired = summaries(rows,candidates)
    cfg.output.mkdir(exist_ok=True, parents=True)
    for name,table in (("per_draw", rows),("stability",metrics),("gene_frequency",frequency),("paired_stability",paired)):
        write_tsv(cfg.output/(name+".tsv"),table)
    provenance = dict(draws=cfg.draws,acquisition_seed=cfg.seed,schedule_sha256=_digest(schedule),
                      roles_sha256=_digest(cfg.design/"roles.json"),discovery_sha256=_digest(cfg.discovery/"panels.h5ad"),
                      interpretation="Descriptive selection stability conditional on registered acquisition and eligible draws.")
    if cfg.refresh_native:
        paths=[schedule.parent/f"draw-{i:04d}"/"native_panel.tsv" for i in range(1,cfg.draws+1)]
        source_hashes=[f"{path.parent.name} {_digest(path)}" for path in paths if path.is_file()]
        provenance.update(native_candidate_draw_files=len(source_hashes),
                          native_candidate_source_digest=hashlib.sha256("\n".join(source_hashes).encode()).hexdigest(),
                          method_budget_draw_records=len(rows),expected_records=cfg.draws*len(cfg.budgets)*len(CORE))
    (cfg.output/"summary.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__ == "__main__":
    main()
