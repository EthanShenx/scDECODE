"""Verify the registered conditional-mean readout under three common control references in discovery."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ipf_design import read,save,write_json
from scdecode.estimate import adjusted_design


def check(root):
    d=root/"analysis/design"
    ds=root/"analysis/discovery"
    w=read(d/"weights.tsv")
    primary=read(ds/"scores.tsv").query("method == 'scDECODE'").set_index(["cell_type","pathway"]).score
    profiles=read(d/"discovery_profiles.tsv")
    import json
    cov=json.loads((d/"discovery_design.json").read_text())["covariates"]
    rows=[]
    for cell,p in profiles.groupby("cell_type"):
        controls={}
        changes={}
        for species,g in p.groupby("species"):
            g=g.reset_index(drop=True)
            x=read(ds/f'{species}_{cell.replace(" ","_")}_donor_means.tsv.gz').set_index("donor_id").loc[g.donor_id]
            design=adjusted_design(g,covariates=cov[species])
            moments=design.weights@x.iloc[design.rows].to_numpy()
            controls[species]=pd.Series(moments[0],index=x.columns)
            changes[species]=pd.Series(moments[1]-moments[0],index=x.columns)
        for fraction in (0,.5,1):
            ref=fraction*controls["human"]+(1-fraction)*controls["mouse"]
            # Native absolute transport adds each species' fitted mean change to the same reference.
            difference=(ref+changes["human"])-(ref+changes["mouse"])
            for name,g in w.groupby("pathway"):
                score=abs(float(g.weight@difference.loc[g.gene].to_numpy()))
                rows.append((cell,name,fraction,score,float(primary.loc[cell,name])))
    out=root/"analysis/results/reference"
    out.mkdir(exist_ok=True,parents=True)
    tab=pd.DataFrame(rows,columns=["cell_type","pathway","human_reference_weight","score","locked_score"])
    error=float((tab.score-tab.locked_score).abs().max())
    if not np.allclose(tab.score,tab.locked_score,atol=1e-10,rtol=1e-8):
        raise ValueError("Conditional mean readout changed with its common reference")
    save(tab,out/"common_reference_scores.tsv")
    write_json({"maximum_absolute_score_difference":error,"references":[0,.5,1],
                "interpretation":"A shared additive control reference cancels in the measured signed mean difference."},out/"summary.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    check(p.parse_args().root)
