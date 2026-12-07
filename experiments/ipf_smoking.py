"""Refit a prespecified smoking-adjusted discovery sensitivity from the locked donor measurements."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ipf_design import read,save,sha,write_json
from scdecode.estimate import adjusted_design


def prepare(root):
    d=root/"analysis/design"
    disc=root/"analysis/discovery"
    dest=root/"analysis/design_smoking"
    out=root/"analysis/discovery_smoking"
    dest.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    reg=json.loads((d/"discovery_design.json").read_text())
    reg["covariates"]["human"].append("tobacco")
    meta=read(d/"discovery_profiles.tsv")
    profile=meta.merge(read(root/"qc/adams-clinical.tsv")[["donor_id","tobacco"]],on="donor_id",how="left",validate="many_to_one")
    if profile.loc[profile.species.eq("human"),"tobacco"].isna().any():
        raise ValueError("Missing discovery smoking history")
    if not (dest/"design.lock.json").exists():
        save(profile,dest/"discovery_profiles.tsv")
        write_json(reg,dest/"discovery_design.json")
        for name in ["discovery_gene_logcpm.npz","weights.tsv"]:
            if not (dest/name).exists():
                (dest/name).symlink_to(d/name)
        files=["discovery_profiles.tsv","discovery_design.json","discovery_gene_logcpm.npz","weights.tsv"]
        write_json({"files":{k:sha(dest/k) for k in files}},dest/"design.lock.json")
    raw=np.load(d/"discovery_gene_logcpm.npz")
    genes=raw["genes"].tolist()
    effects=[]
    support=[]
    for (sp,cell),t in profile.groupby(["species","cell_type"]):
        t=t.reset_index(drop=True)
        model=adjusted_design(t,covariates=reg["covariates"][sp],min_donors=3)
        w=model.weights[1]-model.weights[0]
        donor_means=read(disc/f'{sp}_{cell.replace(" ","_")}_donor_means.tsv.gz').set_index("donor_id")
        pb=raw["values"][t.iloc[model.rows].profile_index.to_numpy()]
        sc=donor_means.loc[t.iloc[model.rows].donor_id,genes].to_numpy()
        for method,x in (("scDECODE",sc),("pseudobulk",pb)):
            effects.append(pd.DataFrame({"gene":genes,"method":method,"species":sp,"cell_type":cell,"value":w@x}))
        support.append(dict(species=sp,cell_type=cell,control=model.arms[0],case=model.arms[1]))
    save(pd.concat(effects).pivot(index=["gene","cell_type","method"],columns="species",values="value").reset_index(),out/"effects.tsv")
    save(pd.DataFrame(support),out/"donor_support.tsv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    prepare(p.parse_args().root)
