"""Independent published pathology-defined Visium comparison for locked nominations.

`prepare ROOT` extracts the complete unthresholded cross-species DESeq2 gene
table (Franzen et al., Table 7) without computing pathway scores. `evaluate
ROOT` uses all frozen nominations. Primary tissue estimates use the registered
weights only at complete coverage. A separately labelled available-member
description uses identical genes across both species and both mouse times.
"""
import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile
import hashlib
import json

import numpy as np
import pandas as pd


NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
CONTRASTS = {
    "mouse_d7": ("I","B","C","F","G","H"),
    "mouse_d21": ("U","N","O","R","S","T"),
    "human_ipf": ("AH","Z","AA","AD","AE","AF"),
}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def extract(path):
    out=[]
    with ZipFile(path) as z:
        strings=["".join(n.itertext()) for n in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheets=ET.fromstring(z.read("xl/workbook.xml")).find(NS+"sheets")
        if sheets[7].get("name")!="S. Table 7":
            raise ValueError("Unexpected published spreadsheet layout.")
        with z.open("xl/worksheets/sheet8.xml") as f:
            for _,row in ET.iterparse(f,events=("end",)):
                if row.tag!=NS+"row":
                    continue
                values={}
                for cell in row.findall(NS+"c"):
                    raw=cell.findtext(NS+"v")
                    if raw is not None:
                        col=re.sub(r"\d+$","",cell.get("r"))
                        values[col]=strings[int(raw)] if cell.get("t")=="s" else raw
                idx=int(row.get("r"))
                if idx==4:
                    for source,cols in CONTRASTS.items():
                        expected=["gene_hs" if source=="human_ipf" else "gene_mm","log2FoldChange","lfcSE","padj","design","species"]
                        if [values.get(c) for c in cols]!=expected:
                            raise ValueError(f"Incorrect {source} source-table header.")
                if idx>4:
                    for source,cols in CONTRASTS.items():
                        gene,effect,se,padj,design,species=(values.get(c) for c in cols)
                        if gene:
                            out.append((source,gene,effect,se,padj,design,species))
                row.clear()
    table=pd.DataFrame(out,columns=["source","native_gene_symbol","log2_fold_change","gene_standard_error",
                                    "adjusted_pvalue","published_design","published_species"])
    for key in ("log2_fold_change","gene_standard_error","adjusted_pvalue"):
        table[key]=pd.to_numeric(table[key],errors="coerce")
    return table


def prepare(root):
    study=root/"qc/orthogonal_sources"
    path=study/"41588_2024_1819_MOESM3_ESM.xlsx"
    raw=extract(path)
    orth=pd.read_table(root/"references/registry/orthologs.tsv")
    parts=[]
    for source,group in raw.groupby("source"):
        species="human" if source=="human_ipf" else "mouse"
        registry=orth.loc[orth[species+"_symbol_unique"],["ortholog_id",species+"_symbol"]].rename(
            columns={species+"_symbol":"native_gene_symbol"})
        if registry.native_gene_symbol.duplicated().any():
            raise ValueError("Frozen symbol crosswalk is ambiguous.")
        group=group.copy()
        group["duplicate_native_symbol"]=group.native_gene_symbol.duplicated(keep=False)
        group=group.merge(registry,on="native_gene_symbol",how="left",validate="many_to_one")
        group["eligible"]=group.ortholog_id.notna() & ~group.duplicate_native_symbol & group.log2_fold_change.notna()
        parts.append(group)
    source=pd.concat(parts,ignore_index=True)
    source.to_csv(study/"Franzen_table7_gene_effects.tsv.gz",sep="\t",index=False)
    audit=source.groupby("source").agg(published_genes=("native_gene_symbol","size"),mapped_unique_finite=("eligible","sum"),
                                        adjusted_p_over_05=("adjusted_pvalue",lambda v:int((v>.05).sum())),
                                        duplicated_symbols=("duplicate_native_symbol","sum"))
    audit.to_csv(study/"Franzen_table7_audit.tsv",sep="\t")
    print(audit.to_string(),flush=True)


def evaluate(root):
    d=root/"analysis/design"
    f=root/"analysis/discovery"
    raw_path=root/"qc/orthogonal_sources/Franzen_table7_gene_effects.tsv.gz"
    lock=f/"prediction-lock.sha256"
    if not lock.is_file() or not any(line.split()[0]==sha(f/"three_nominations.tsv") and line.rstrip().endswith("/three_nominations.tsv")
                                     for line in lock.read_text().splitlines()):
        raise ValueError("Frozen nomination digest is missing or mismatched.")
    top=pd.read_table(f/"three_nominations.tsv")
    key=["cell_type","pathway"]
    if len(top)!=3 or top.duplicated(key).any() or set(top.method)!={"scDECODE"}:
        raise ValueError("The independent comparison requires three distinct frozen scDECODE nominations.")
    rep_path=root/"analysis/results/rankings/nominations.tsv"
    rep=pd.read_table(rep_path)[key+["signed_gap","gap_lower_bonferroni","gap_upper_bonferroni","directional_material_gap"]]
    top=top.merge(rep,on=key,how="left",validate="one_to_one")
    weight=pd.read_table(d/"weights.tsv")
    source=pd.read_table(raw_path).query("eligible").pivot(index="ortholog_id",columns="source",values="log2_fold_change")
    rows,genes=[],[]
    for rec in top.itertuples():
        group=weight.loc[weight.pathway.eq(rec.pathway)]
        if "cell_type" in group:
            group=group.loc[group.cell_type.eq(rec.cell_type)]
        registered=group.set_index("gene")["weight"]
        if not len(registered) or not np.allclose(registered,1/len(registered)):
            raise ValueError("Expected frozen, equal registered gene weights.")
        v=source.reindex(registered.index)[list(CONTRASTS)]
        observed=v.notna().all(axis=1)
        n=int(observed.sum())
        genes.extend(v.assign(pathway=rec.pathway,cell_type=rec.cell_type,
                              weight=registered,complete_across_sources=observed).reset_index().to_dict("records"))
        complete=n==len(registered)
        for day in (7,21):
            mean=v.loc[observed].mean() if n else pd.Series(dtype=float)
            human=mean.get("human_ipf",np.nan)
            mouse=mean.get(f"mouse_d{day}",np.nan)
            gap=human-mouse
            prediction=rec.human-rec.mouse
            rows.append(dict(cell_type=rec.cell_type,pathway=rec.pathway,mouse_day=day,
                             pipeline_predicted_gap=prediction,replication_gap=rec.signed_gap,
                             replication_lower=rec.gap_lower_bonferroni,replication_upper=rec.gap_upper_bonferroni,
                             replication_directional_material_gap=rec.directional_material_gap,
                             members=len(registered),common_members=n,source_fraction=n/len(registered),
                             registered_spatial_human_effect=human if complete else np.nan,
                             registered_spatial_mouse_effect=mouse if complete else np.nan,
                             registered_spatial_gap=gap if complete else np.nan,
                             common_subset_human_effect=human,common_subset_mouse_effect=mouse,common_subset_gap=gap,
                             common_subset_direction_agrees=bool(np.sign(gap)==np.sign(prediction)) if n and gap and prediction else None,
                             coverage_status="complete_registered_weights" if complete else "incomplete_common_subset_descriptive",
                             independent_specificity="mixed-cell histology region; mouse day differs from day 14",
                             quantitative_validation="unavailable for same cell type and stage"))
    out=root/"analysis/results/orthogonal"
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(genes).to_csv(out/"spatial_gene_coverage.tsv",sep="\t",index=False)
    pd.DataFrame(rows).to_csv(out/"spatial_published.tsv",sep="\t",index=False)
    report={"registered_nominations":3,"mouse_time_points":[7,21],"study":"Franzen et al. 2024",
            "tissue_measurement":"Author Table 7 pathology-selected lung Visium spot pseudobulk effects",
            "panel_nominations_sha256":sha(f/"three_nominations.tsv"),"original_workbook_sha256":sha(root/"qc/orthogonal_sources/41588_2024_1819_MOESM3_ESM.xlsx"),
            "published_pathway_intervals":"Cross-gene covariance is absent in Table 7. Gene standard errors are insufficient for a pathway interval.",
            "independent_cell_type_day14_measurement":"unavailable",
            "positive_control":"Tsukui et al. 2020 locate collagen-producing CTHRC1-positive fibroblasts in mouse lung fibrosis and human IPF lesions. This is independent shared localization evidence."}
    (out/"adjudication.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","evaluate"))
    p.add_argument("root",type=Path)
    args=p.parse_args()
    (prepare if args.command=="prepare" else evaluate)(args.root)
