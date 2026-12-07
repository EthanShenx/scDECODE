"""Check locks and create the server-side decision report from completed IPF benchmark tables."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta


def load(p):
    return json.loads(p.read_text())


def read(p):
    return pd.read_table(p)


def f(x):
    return "unavailable" if pd.isna(x) else f"{x:.3f}"


def run(root):
    a=root/"analysis"
    out=a/"results"
    for stage in ("discovery","freeze","replication","rank","panel","split44","split45","donor_errors","aged","aran","aran_common","normalization","clinical","smoking"):
        if not (a/"status"/f"{stage}.done").is_file():
            raise RuntimeError(f"Incomplete stage {stage}")
    for line in (a/"discovery/prediction-lock.sha256").read_text().splitlines():
        expected,path=line.split(maxsplit=1)
        with Path(path).open("rb") as handle:
            if hashlib.file_digest(handle,"sha256").hexdigest()!=expected:
                raise ValueError("Prediction archive differs from its lock")
    counts=load(root/"qc/independent-count-check.json")
    if any(row["mismatched_coordinates"]!=0 for row in counts.values()):
        raise ValueError("Independent pseudobulks did not agree")
    rk=out/"rankings"
    pn=out/"panels"
    stats=load(rk/"summary.json")
    cal=load(a/"calibration/summary.json")
    agreement_cal=load(a/"calibration/agreement/summary.json")
    pcal=load(a/"calibration/panel_summary.json")
    valid_scenarios=[]
    for s in pcal["scenarios"]:
        n=s["runs"]
        covered=round(n*s["joint_95_coverage"])
        coverage_hi=beta.ppf(.975,covered+1,n-covered) if covered<n else 1.
        valid_scenarios.append(coverage_hi>=.95)
    panel_calibrated=bool(pcal["null_submodel_pass"] and all(valid_scenarios) and
                          pcal["unrestricted_molecular_calibration"]=="validated")
    rank=read(rk/"paired_comparisons.tsv")
    noms=read(rk/"nominations.tsv")
    common=read(rk/"discovery_agreement.tsv")
    identified=read(rk/"targets.tsv")
    patterns=["opposite_direction","same_direction_unequal","concentrated_in_one_species","similar","unresolved"]
    pattern_counts=identified.groupby(["cell_type","pattern"]).size().reindex(
        pd.MultiIndex.from_product([sorted(identified.cell_type.unique()),patterns],names=["cell_type","pattern"]),fill_value=0)
    pattern_counts.rename("targets").reset_index().to_csv(rk/"pattern_denominators.tsv",sep="	",index=False)
    pat=read(rk/"pattern_accuracy.tsv")
    frame=pd.MultiIndex.from_product([sorted(identified.cell_type.unique()),patterns,["scDECODE","CAMO","singIST","pseudobulk"]],
                                    names=["cell_type","pattern","method"]).to_frame(index=False)
    frame=frame.merge(pat[pat.placement.eq("bottom")],on=["cell_type","pattern","method"],how="left")
    for col in ["n_targets","scored"]:
        frame[col]=frame[col].fillna(0).astype(int)
    frame.to_csv(rk/"pattern_accuracy_full.tsv",sep="	",index=False)
    panels=read(pn/"panels.tsv")
    panel_cmp=read(pn/"paired_primary.tsv")
    if set(rank.comparator)!={"CAMO","singIST","pseudobulk"} or set(panel_cmp.comparator)!={"CAMO","singIST","pseudobulk","design_only"}:
        raise ValueError("Missing registered paired comparison")
    m=read(rk/"macro_accuracy.tsv")
    miss_check=(rank[["missing_top_difference","complete_case_difference"]]>0).all().all()
    superior=bool(stats["coverage_pass"] and cal["primary_calibration_pass"] and miss_check and (rank.lower>0).all())
    general=bool(panel_calibrated and len(panel_cmp)==4 and (panel_cmp.lower>0).all())
    positive=int(noms.directional_material_gap.fillna(False).sum())
    dirs=int(noms.direction_replicated.fillna(False).sum())
    evidence=load(out/"orthogonal/adjudication.json")
    spatial=read(out/"orthogonal/spatial_donor_contrasts.tsv")
    stability=read(out/"discovery_stability/agreement_intervals.tsv")
    training=load(out/"discovery_stability/summary.json")
    if training["scheduled"]!=200 or training["native_draws_present"]!=200:
        raise RuntimeError("Incomplete paired discovery refits")
    selector=read(out/"panel_stability/stability.tsv")
    sel_draws=read(out/"panel_stability/per_draw.tsv")
    selector_audit=load(out/"panel_stability/summary.json")
    if (selector_audit.get("native_candidate_draw_files")!=200 or selector_audit.get("method_budget_draw_records")!=2400 or
            len(selector)!=12 or not selector.attempted.eq(200).all() or len(sel_draws)!=2400 or
            sel_draws.duplicated(["draw","method","budget"]).any() or
            sel_draws.reason.fillna("").str.contains("native fit unavailable for this donor draw").any()):
        raise RuntimeError("Incomplete panel selector stability")
    if len(spatial)!=6 or not spatial.status.eq("descriptive_small_n").all():
        raise RuntimeError("Incomplete spatial cohort analysis")
    for seed in (43,44,45):
        audit=read(out/f"panel_archive_check/split_{seed}.tsv")
        if audit.empty or not np.allclose(audit.reported,audit.archived,atol=1e-10,rtol=1e-10):
            raise ValueError(f"Panel decoder archive mismatch for split {seed}")
    figures=out/"figures"
    verified=load(figures/"verification.json")
    if sorted(item["figure"] for item in verified)!=list(range(1,6)):
        raise RuntimeError("Missing figure layout verification")
    for item in verified:
        for suffix in ("pdf","png"):
            matches=list(figures.glob(f"{item['figure']:02d}_*.{suffix}"))
            if len(matches)!=1 or matches[0].stat().st_size<1000:
                raise RuntimeError("Incomplete figure artifact")
            with matches[0].open("rb") as handle:
                if hashlib.file_digest(handle,"sha256").hexdigest()!=item[f"{suffix}_sha256"]:
                    raise RuntimeError("Figure changed after layout verification")
    decision={"cohorts":"Adams/Strunz discovery, Habermann/young day-14 Truchi replication",
              "replicated_nomination_directions":dirs,"replicated_material_nominations":positive,
              "nominations_reported":len(noms),"orthogonal_cell_type_day14":evidence["independent_cell_type_day14_measurement"],"ranking_coverage_pass":stats["coverage_pass"],
              "ranking_calibration_pass":cal["primary_calibration_pass"],"ranking_sensitivity_pass":bool(miss_check),
              "all_three_lower_bounds_positive":bool((rank.lower>0).all()),"ranking_superiority_supported":superior,
              "panel_interval_coverage_pass_in_tested_submodels":bool(all(valid_scenarios)),
              "panel_calibration_pass":panel_calibrated,"general_panel_superiority_supported":general,
              "formal_consistency_supported":bool(agreement_cal["formal_native_consistency_supported"]
                                                  and (stability.set_index("comparator").loc[["CAMO","singIST"],"fixed_target_lower"]>0).all()),
              "paired_discovery_refits":training["native_draws_present"],
              "verified_figure_pairs":len(verified),
              "scope_of_agreement":"Common-target rank agreement and paired discovery refits"}
    (out/"decisions.json").write_text(json.dumps(decision,indent=2)+"\n")
    lines=["# IPF benchmark results","","## Cohorts and effective sample sizes","",
        "The common Adams discovery reference had 27 IPF and 13 control donors across both cell types. The age and sex common-support fit retained 27 IPF and seven control donors. Strunz contributed four injured mice and seven controls for macrophages and four injured mice and six controls for vascular endothelium.",
        "","Habermann contributed 12 IPF and ten control donors for macrophages and 11 IPF and nine control donors for vascular endothelium. Young Truchi mice contributed three independently identified animals per arm in each cell type.",
        "","## Independent biological replication","",
        f"{dirs} of {len(noms)} signed discovery nominations had the same direction in external donors. "
        f"{positive} cleared the multiplicity-adjusted material gap of 0.25 mean log2-expression units.","",
        "| Nomination | Cell type | Discovery gap | Replication gap | Simultaneous interval |",
        "|---|---|---:|---:|---|"]
    for row in noms.itertuples():
        lines.append(f"| {row.pathway} | {row.cell_type} | {f(row.predicted_signed_gap)} | {f(row.signed_gap)} | "
                     f"[{f(row.gap_lower_bonferroni)}, {f(row.gap_upper_bonferroni)}] |")
    lines+=["",f"The frozen sign, materiality and equivalence rules left {int((identified.pattern=='unresolved').sum())} "
            f"of {len(identified)} pathway–cell-type patterns unresolved. The continuous ranking retains those targets. "
            "Counts and accuracy for every registered response pattern are in `rankings/pattern_accuracy_full.tsv`."]
    lines+=["","The independent spatial study measured mixed-cell histological regions in human lung and in mice at days 7 and 21. Cell-type-specific day-14 validation is unavailable. All measured genes, coverage and directional comparisons for both mouse days are archived in `orthogonal/spatial_published.tsv`. [Franzen et al.](https://doi.org/10.1038/s41588-024-01819-2)"]
    lines+=["","In an independent reconstruction from raw spatial counts, four human IPF and four control donors contributed pathology-annotated regions. Each mouse comparison had six injured and three control animals. The intervals adjust across all six contrasts.","",
            "| Pathway | Mouse day | Human change | Mouse change | Human minus mouse | Simultaneous interval |","|---|---:|---:|---:|---:|---|"]
    for r in spatial.itertuples():
        lines.append(f"| {r.pathway} | {r.mouse_day} | {f(r.human_effect)} | {f(r.mouse_effect)} | {f(r.donor_tissue_gap)} | [{f(r.lower_six_contrasts)}, {f(r.upper_six_contrasts)}] |")
    lines+=["","CTHRC1-positive collagen-producing fibroblasts have published localization evidence in human and mouse fibrotic tissue. Fibroblasts lacked sufficient Strunz control donors for the primary ranking. [Tsukui et al.](https://doi.org/10.1038/s41467-020-15647-5)","",
        "## Ranking accuracy","","| Method | Macro-average Spearman correlation |","|---|---:|"]
    lines.extend(f"| {r.method} | {f(r.bottom)} |" for r in m.itertuples())
    lines+=["","| Paired comparator | scDECODE improvement | Simultaneous interval | Valid donor resamples |","|---|---:|---|---:|"]
    for r in rank.itertuples():
        lines.append(f"| {r.comparator} | {f(r.difference)} | [{f(r.lower)}, {f(r.upper)}] | {r.valid_draws} |")
    lines+=["", "The age- and smoking-adjusted clinical sensitivity had insufficient common support in Habermann. The overlapping age range collapsed to age 54, where the retained case and control had different sex. The center-adjusted primary comparison does not resolve age confounding.","",f"The all-three ranking superiority decision is **{'supported' if superior else 'unsupported'}**. "
             f"The registered coverage criterion {'passed' if stats['coverage_pass'] else 'failed'} "
             f"and the primary simulation calibration {'passed' if cal['primary_calibration_pass'] else 'failed'}.","",
             "## Agreement between methods","","| Cell type | Comparator | Common pathways | Rank agreement with scDECODE |","|---|---|---:|---:|"]
    for r in common.loc[common.method_a.eq("scDECODE")].itertuples():
        lines.append(f"| {r.cell_type} | {r.method_b} | {r.shared_scores} | {f(r.rho)} |")
    lines+=["","The discovery agreement calibration under shared noise failed. Positive agreement estimates are descriptive.","",
            "The paired discovery-donor resamples give the following descriptive intervals for macro-average rank agreement.","",
            "| Comparator | Valid discovery draws | Paired interval |","|---|---:|---|"]
    for r in stability.itertuples():
        lines.append(f"| {r.comparator} | {r.draws_valid}/{r.draws_scheduled} | [{f(r.lower)}, {f(r.upper)}] |")
    lines+=["","## Held-out gene panels","","| Ten-gene selector | Status | Squared error | Design-only error | Relative gain |","|---|---|---:|---:|---:|"]
    for row in panels.loc[panels.budget.eq(10)&~panels.method.str.startswith("random_")].itertuples():
        lines.append(f"| {row.method} | {row.status} | {f(getattr(row,'E',np.nan))} | {f(getattr(row,'E0',np.nan))} | {f(getattr(row,'gain',np.nan))} |")
    lines+=["","| Comparison | Comparator error minus scDECODE error | Simultaneous interval | Paired draws |","|---|---:|---|---:|"]
    for r in panel_cmp.itertuples():
        lines.append(f"| {r.comparator} | {f(r.estimate)} | [{f(r.lower)}, {f(r.upper)}] | {r.valid_draws}/{r.planned_draws} |")
    random=panels.loc[panels.budget.eq(10)&panels.method.str.startswith("random_"),"E"].dropna()
    sc_error=panels.loc[panels.budget.eq(10)&panels.method.eq("scDECODE"),"E"].item()
    lines+=["",f"{(random<sc_error).sum()} of {len(random)} expression-matched random ten-gene panels had lower held-out error than scDECODE. Their median error was {f(random.median())}.",
            "","| Ten-gene selector | Feasible discovery draws | Mean pairwise Jaccard overlap |","|---|---:|---:|"]
    for r in selector.loc[selector.budget.eq(10)].itertuples():
        lines.append(f"| {r.method} | {r.feasible}/{r.attempted} | {f(r.mean_pairwise_jaccard)} |")
    lines+=["",f"The general panel superiority decision is **{'supported' if general else 'unsupported'}**. "
            f"The smallest simulated joint coverage of the nominal 95% intervals was "
            f"{min(s['joint_95_coverage'] for s in pcal['scenarios']):.1%}.","",
            "## Interpretation","","The signed contrasts compare these human IPF donors and these day-14 bleomycin mouse cohorts. Disease stage, sample collection and preparation also differ between cohorts. The effective mouse sample size in primary replication is three animals per arm.",
            "","The five figures are in `figures/`. Donor-level uncertainty, method coverage, response-pattern accuracy, leave-one-animal-out results and noise-adjusted rankings are in `rankings/`. The aged, Aran and normalization directories hold the sensitivity results. `panels/` holds per-selector losses, molecular-family errors and paired comparisons. Seed sensitivities and held-out donor errors are archived alongside the panel results."]
    (out/"benchmark-report.md").write_text("\n".join(lines)+"\n")
    manifest=out/"SHA256SUMS"
    entries=[]
    for item in sorted(out.rglob("*")):
        if item.is_file() and item!=manifest:
            with item.open("rb") as handle:
                entries.append(f"{hashlib.file_digest(handle,'sha256').hexdigest()}  {item.relative_to(out)}")
    manifest.write_text("\n".join(entries)+"\n")
    print(json.dumps(decision,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
