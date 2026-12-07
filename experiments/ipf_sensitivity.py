"""Evaluate frozen scores in older Truchi mice, independent Aran animals, or on a shared normalization scale."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from experiments.ipf_design import (donor_counts, feature_map, keep_profiles, map_features, metadata,
                                    pathway_values, read, save, write_json)
from experiments.ipf_rankings import discovery_scores, evaluate


def run(root, analysis, draws):
    dest=root/"analysis/results"/analysis
    dest.mkdir(exist_ok=True,parents=True)
    d=root/"analysis/design"
    f=root/"analysis/discovery"
    spec=json.loads((d/"discovery_design.json").read_text())
    scores=read(f/"scores.tsv")
    weights=read(d/"weights.tsv")
    genes=sorted(weights.gene.unique())
    universe=read(d/"replication_universe.tsv")
    external=read(root/"analysis/replication/external_pathways.tsv")
    registry=read(root/"references/registry/orthologs.tsv")
    if analysis in {"clinical","smoking"}:
        if analysis=="smoking":
            scores=read(root/"analysis/discovery_smoking/smoking_scores.tsv")
        clinical=read(root/"qc/habermann-clinical.tsv")
        keep_cols=["donor_id","age_years","sex","tobacco","processing_site"]
        human=external.loc[external.species.eq("human")].drop(columns=["age_years","sex"],errors="ignore")
        human=human.merge(clinical[keep_cols],on="donor_id",validate="many_to_one")
        if human.donor_id.nunique()!=external.loc[external.species.eq("human"),"donor_id"].nunique():
            raise ValueError("Incomplete clinical donor crosswalk")
        human["age_years"]=pd.to_numeric(human.age_years,errors="raise")
        external=pd.concat([human,external[external.species.eq("mouse")]],ignore_index=True)
        spec["replication_covariates"]["human"]=["collection_site","age_years","sex","tobacco"]
        save(human[["donor_id","condition","cell_type","collection_site",*keep_cols[1:]]].drop_duplicates(),dest/"clinical_support.tsv")
    elif analysis=="normalization":
        alt=read(f/"cpm_sensitivity_effects.tsv")
        pb=read(f/"effects.tsv").query("method == 'pseudobulk'")
        scores=discovery_scores(universe,weights,pd.concat([alt,pb]),read(f/"native.tsv"))
    else:
        if analysis=="aged":
            s="GSE234197_aged"
            mapping=feature_map(root,s,registry)
            meta=keep_profiles(metadata(root,s),spec["cell_types"])
            have=sorted(set(genes)&set(mapping.gene.dropna()))
            mat,totals=donor_counts(root,s,meta,have,mapping)
            meta["full_library_size"]=totals
        else:
            s="GSE111664"
            source=root/"derived"/s
            meta=read(source/"profiles.tsv")
            meta=meta.loc[meta.cells.ge(20)&meta.cell_type.isin(spec["cell_types"])].copy()
            if meta.empty:
                write_json({"series":s,"decision":"no_arm_support","eligible_cell_types":[]},dest/"summary.json")
                return
            orig=read(source/"features.tsv")
            mapping=map_features(orig,registry,"mouse")
            if analysis=="aran_common":
                # Require an explicit feature row in every deposited Aran library.
                mapping=mapping[mapping.libraries_with_feature.eq(10)]
                measured=set(mapping.gene.dropna())
                retained=weights[weights.gene.isin(measured)].copy()
                slots=retained.groupby("pathway").size().rename("available").to_frame().join(
                    read(d/"pathway_coverage.tsv").set_index("pathway").original)
                slots["passes"]=(slots.available>=10)&(4*slots.available>=slots.original)
                weights=retained.loc[retained.pathway.isin(slots.index[slots.passes])].copy()
                weights["weight"]=1/weights.groupby("pathway").gene.transform("size")
                genes=sorted(weights.gene.unique())
                universe=universe.loc[universe.pathway.isin(weights.pathway)]
                human=read(d/"replication_profiles.tsv").query("species == 'human'").reset_index(drop=True)
                hmap=read(d/"GSE135893_feature_map.tsv")
                hvals,hdepth=donor_counts(root,"GSE135893",human,genes,hmap)
                external=pathway_values(human.assign(full_library_size=hdepth),hvals,genes,weights)
                save(slots.reset_index(),dest/"measured_pathway_support.tsv")
                save(weights,dest/"common_weights.tsv")
            have=sorted(set(genes)&set(mapping.gene.dropna()))
            cols=mapping.dropna(subset=["gene"]).set_index("gene").loc[have].row_index.to_numpy(int)-1
            totals=meta.full_library_size.to_numpy()
            if (totals<=0).any():
                raise ValueError("Unusable total library size")
            selected=sparse.load_npz(source/"counts.npz")[meta.row_index.to_numpy(int)-1][:,cols].toarray()
            mat=np.log2(1+1e6*selected/totals[:,None])
        save(meta,dest/"mouse_support.tsv")
        native=pd.DataFrame(mat,columns=have).reindex(columns=genes).to_numpy()
        # All weights from primary remain fixed. A missing assayed gene makes that pathway unmeasurable.
        mouse=pathway_values(meta,native,genes,weights)
        external=pd.concat([external.loc[external.species.eq("human")],mouse],ignore_index=True)
        save(external,dest/"external_pathways.tsv")
        save(weights.loc[~weights.gene.isin(have)],dest/"missing_registry_members.tsv")
    output,summary=evaluate(universe,scores,external,draws=draws,seed=42,min_pathways=20,
                            covariates=spec["replication_covariates"])
    for name,table in output.items():
        save(table,dest/(name+".tsv"))
    write_json(summary,dest/"summary.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("analysis",choices=["aged","aran","normalization","clinical","aran_common","smoking"])
    p.add_argument("--draws",type=int,default=2000)
    args=p.parse_args()
    run(args.root,args.analysis,args.draws)
