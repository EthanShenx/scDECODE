"""Reconstruct the registered secondary spatial pathway measurement per animal/donor.

Prerequisites: ipf_spatial_intake.py and ipf_spatial.py. Run `prepare ROOT` to
sum native raw Visium features over the published histopathology compartments
and technical sections of each donor. Run `evaluate ROOT` after the prediction
lock to compute full-depth donor log2(1+CPM) pathway means and descriptive
Bonferroni Welch intervals across the three nominations and two mouse stages.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.stats import t
from threadpoolctl import threadpool_limits

from experiments.ipf_spatial_intake import registry
from experiments.ipf_spatial import sha


def read_matrix(files, species, basedir):
    if species=="human":
        with h5py.File(basedir/files.name.item(),"r") as f:
            g=f["matrix"]
            x=sparse.csc_matrix((g["data"][:],g["indices"][:],g["indptr"][:]),shape=tuple(g["shape"][:]))
            ids=g["features/id"].asstr()[:]
            types=g["features/feature_type"].asstr()[:]
            barcodes=g["barcodes"].asstr()[:]
    else:
        def path(suffix):
            return basedir/files.loc[files.name.str.endswith(suffix),"name"].item()
        with threadpool_limits(limits=1):
            x=mmread(path("_matrix.mtx.gz")).tocsc()
        ft=pd.read_table(path("_features.tsv.gz"),header=None,dtype=str)
        ids=ft[0].values
        types=ft[2].values
        barcodes=pd.read_table(path("_barcodes.tsv.gz"),header=None,dtype=str)[0].values
    if x.shape!=(len(ids),len(barcodes)) or len(set(barcodes))!=len(barcodes) or x.data.dtype.kind not in "iu" or (x.data<0).any():
        raise ValueError("Invalid filtered Visium matrix.")
    use=types=="Gene Expression"
    return x[use],pd.Index(ids[use]).str.replace(r"\.\d+$","",regex=True),pd.Index(barcodes)


def prepare(root):
    base=root/"qc/orthogonal_sources"
    verified=pd.read_table(base/"expression_files.tsv")
    if set(verified.name)!={r["name"] for r in registry(base)}:
        raise ValueError("Complete independent expression registry required.")
    profiles=[]
    audit=[]
    out=base/"donor_region_counts"
    out.mkdir(exist_ok=True)
    for species,prefix in (("human","hs"),("mouse","mm")):
        groups=verified.loc[verified.species.eq(species)].groupby("slide")
        meta=pd.read_table(base/f"{prefix}_visium_metadata.tsv").set_index("sample_id")
        hist=pd.read_csv(base/f"{prefix}_histo.csv").rename(columns={"sample_slide_id":"sample_id"})
        if hist.duplicated(["sample_id","barcode"]).any():
            raise ValueError("Duplicate slide-qualified histology barcode.")
        totals=defaultdict(list)
        for slide,files in groups:
            row=meta.loc[slide]
            arm=int(row.condition!="control")
            if arm:
                categories=(["Diseased","Suspect Fibrosis"] if species=="human" else
                            ["Inflammation"] if row.day=="d7" else ["Suspect Fibrosis/Fibroplasia"])
                mask=hist.sample_id.eq(slide)&hist.annotation.isin(categories)
                wanted=hist.loc[mask,"barcode"]
            x,genes,barcodes=read_matrix(files,species,base/"expression")
            if genes.has_duplicates:
                raise ValueError(f"Ambiguous original gene IDs in {slide}")
            # Use every filtered control spot. Cases use only independently
            # annotated disease regions, pooling technical sections per donor.
            indices=barcodes.get_indexer(wanted) if arm else np.arange(len(barcodes))
            if (indices<0).any():
                raise ValueError(f"{slide}: histology contains barcodes missing in corresponding filtered RNA")
            aggregate=np.asarray(x[:,indices].sum(axis=1,dtype=np.int64)).ravel()
            donor=row.subject_alias if species=="human" else row.animal
            stage="ipf" if species=="human" else row.day
            key=(species,stage,donor,arm)
            totals[key].append(pd.Series(aggregate,index=genes))
            audit.append(dict(species=species,stage=stage,donor_id=donor,condition=arm,slide=slide,
                              total_filtered_spots=len(barcodes),selected_spots=len(indices),selected_umis=int(aggregate.sum())))
        for key,values in totals.items():
            sp,stage,donor,arm=key
            frame=pd.concat(values,axis=1,join="outer")
            if frame.isna().any().any():
                raise ValueError("Feature reference differs across technical sections of one donor.")
            summed=frame.sum(axis=1)
            profiles.append(dict(species=sp,stage=stage,donor_id=donor,condition=arm,sections=len(values),
                                 full_library_size=int(summed.sum())))
            summed.rename_axis("gene").rename("count").to_csv(out/f"{sp}-{donor}.tsv.gz",sep="\t")
    profile=pd.DataFrame(profiles)
    if profile.donor_id.duplicated().any() or profile.full_library_size.min()<=0:
        raise ValueError("Duplicate or unmeasured independent donors.")
    section=pd.DataFrame(audit)
    if section.selected_umis.sum()!=profile.full_library_size.sum():
        raise ValueError("Count mass differs after section pooling.")
    profile.to_csv(out/"profiles.tsv",sep="\t",index=False)
    section.to_csv(out/"regions_by_section.tsv",sep="\t",index=False)
    print(profile.groupby(["species","stage","condition"]).size().to_string(),flush=True)


def evaluate(root):
    out=root/"analysis/results/orthogonal"
    published=pd.read_table(out/"spatial_published.tsv")
    original=json.loads((out/"adjudication.json").read_text())
    if sha(root/"analysis/discovery/three_nominations.tsv")!=original["panel_nominations_sha256"] or len(published)!=6:
        raise ValueError("The independent analysis is missing its primary frozen evidence registry.")
    source=root/"qc/orthogonal_sources/donor_region_counts"
    profile=pd.read_table(source/"profiles.tsv")
    orth=pd.read_table(root/"references/registry/orthologs.tsv").set_index("ortholog_id")
    weights=pd.read_table(root/"analysis/design/weights.tsv")
    scores=[]
    for rec in profile.itertuples():
        data=pd.read_table(source/f"{rec.species}-{rec.donor_id}.tsv.gz").set_index("gene")["count"]
        if int(data.sum())!=rec.full_library_size:
            raise ValueError("Independent donor full library size changed.")
        for cell,path in published[["cell_type","pathway"]].drop_duplicates().itertuples(index=False,name=None):
            group=weights.loc[weights.pathway.eq(path)]
            if "cell_type" in group:
                group=group.loc[group.cell_type.eq(cell)]
            ids=orth.loc[group.gene,rec.species+"_gene_id"]
            counts=data.reindex(ids)
            values=np.log2(1+1e6*counts.to_numpy()/rec.full_library_size)
            complete=np.isfinite(values).all()
            scores.append(dict(cell_type=cell,pathway=path,species=rec.species,stage=rec.stage,
                               condition=rec.condition,donor_id=rec.donor_id,members=len(counts),
                               measured_members=counts.notna().sum(),value=float(group.weight.to_numpy()@values) if complete else np.nan))
    donors=pd.DataFrame(scores)
    donors.to_csv(out/"spatial_donor_pathways.tsv",sep="\t",index=False)
    rows=[]
    for row in published.itertuples():
        sub=donors.loc[donors.cell_type.eq(row.cell_type)&donors.pathway.eq(row.pathway)]
        val=[sub.loc[sub.stage.eq(stage)&sub.condition.eq(condition),"value"] for stage,condition in (
            ("ipf",1),("ipf",0),(f"d{row.mouse_day}",1),(f"d{row.mouse_day}",0))]
        assumed_counts=[4,4,6,3]
        sizes=[v.notna().sum() for v in val]
        outrow=dict(cell_type=row.cell_type,pathway=row.pathway,mouse_day=row.mouse_day,
                    human_case=sizes[0],human_control=sizes[1],mouse_case=sizes[2],mouse_control=sizes[3])
        if sizes!=assumed_counts:
            rows.append(dict(outrow,status="incomplete_fixed_member_or_donor_support"))
            continue
        effects=np.array([v.mean() for v in val])
        variance=np.array([v.var(ddof=1)/len(v) for v in val])
        df=(variance.sum()**2/(variance**2/(np.asarray(sizes)-1)).sum()) if variance.sum() else np.inf
        gap=effects@[1,-1,-1,1]
        radius=t.ppf(1-.05/(2*6),df)*np.sqrt(variance.sum())
        rows.append(dict(outrow,status="descriptive_small_n",human_effect=effects[0]-effects[1],mouse_effect=effects[2]-effects[3],
                         donor_tissue_gap=gap,lower_six_contrasts=gap-radius,upper_six_contrasts=gap+radius,
                         welch_df=df,predicted_gap=row.pipeline_predicted_gap,
                         same_tissue_direction=bool(np.sign(gap)==np.sign(row.pipeline_predicted_gap))))
    pd.DataFrame(rows).to_csv(out/"spatial_donor_contrasts.tsv",sep="\t",index=False)
    receipt={
        "study":"Franzen et al. 2024, E-MTAB-14121 and GSE267904",
        "assay":"filtered 10x Visium counts with independent pathologist spot annotations",
        "control_regions":"all filtered tissue spots",
        "human_cases":"Diseased and Suspect Fibrosis regions",
        "day7_mouse_cases":"Inflammation regions",
        "day21_mouse_cases":"Suspect Fibrosis/Fibroplasia regions",
        "normalization":"Pool counts across regions and sections of each biological donor, normalize to full gene-expression library, then apply log2(1+CPM) before the frozen equal-weight pathway mean.",
        "uncertainty":"Independent donor group means with a Welch-Satterthwaite approximation and simultaneous two-sided 95% Bonferroni intervals across 3 nominations and 2 mouse injury time points. Descriptive small-cohort sensitivity.",
        "discovery_nominations_sha256":original["panel_nominations_sha256"],
        "expression_manifest_sha256":sha(root/"qc/orthogonal_sources/expression_files.tsv"),
        "full_gene_coverage_contrasts":sum(r["status"]=="descriptive_small_n" for r in rows),
        "eligible_comparisons":len(rows),
        "cell_type_and_stage":"Mixed tissue and non-day-14 cohorts make this a compartment-level comparison.",
    }
    (out/"spatial_donor_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","evaluate"))
    p.add_argument("root",type=Path)
    args=p.parse_args()
    (prepare if args.command=="prepare" else evaluate)(args.root)
