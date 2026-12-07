import json

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from experiments.ipf_native import resamples
from experiments.ipf_panel_stability import EFFECTS, NATIVE, select_stability, summaries
from experiments.ipf_panels import _priority_sets


def test_native_draw_abstentions_and_paired_stability(tmp_path):
    rng = np.random.default_rng(17)
    design, discovery = tmp_path/"design", tmp_path/"discovery"
    native = discovery/"native_stability"
    design.mkdir()
    native.mkdir(parents=True)
    genes = [f"g{i:02}" for i in range(12)]
    roles = dict(candidates=genes, normalizers=["depth"], anchors=[], reporter_modules=[["r1","r2"]],
                 candidate_modules=[], states={"fibroblasts":["fibroblasts"]}, covariates=[])
    (design/"roles.json").write_text(json.dumps(roles))
    (design/"discovery_design.json").write_text(json.dumps({"covariates":{"human":[],"mouse":[]}}))
    members = pd.DataFrame({"pathway":["A"]*6+["B"]*6,"gene":genes})
    members.to_csv(design/"candidate_members.tsv",sep="\t",index=False)
    rows,counts = [],[]
    for study,species in (("GSE136831","human"),("GSE141259","mouse")):
        for arm in (0,1):
            for j in range(5):
                donor = f"{study}-{arm}-{j}"
                rows.append((study,species,arm,donor,"fibroblasts"))
                block = rng.poisson(np.exp(1+rng.normal(0,.15,15)+arm*np.linspace(0,1,15)),size=(36,15))
                block[:,-1]=10
                counts.append(block)
    profile = pd.DataFrame(rows,columns=["study","species","condition","donor_id","cell_type"])
    profile["profile_index"]=np.arange(len(profile))
    profile.to_csv(design/"discovery_profiles.tsv",sep="\t",index=False)
    np.savez(design/"discovery_gene_logcpm.npz",genes=np.array(genes),values=np.vstack([np.log1p(x[:,:12].sum(0)) for x in counts]))
    obs = profile.loc[profile.index.repeat(36)].reset_index(drop=True)
    obs["state"]=obs.cell_type
    obs.index=[f"c{i}" for i in range(len(obs))]
    ad.AnnData(sparse.csr_matrix(np.vstack(counts)),obs=obs,var=pd.DataFrame(index=[*genes,"r1","r2","depth"])).write_h5ad(discovery/"panels.h5ad")
    resamples(profile,3,8).to_csv(native/"draw_donors.tsv",sep="\t",index=False)
    for n in (1,3):
        target=native/f"draw-{n:04d}"
        target.mkdir()
        pd.DataFrame(dict(method=["CAMO","CAMO","singIST","singIST"],cell_type="fibroblasts",pathway=["A","B","A","B"],
                          value=[.3,.5,80,100])).to_csv(target/"native_panel.tsv",sep="\t",index=False)
    selections,candidates,_=select_stability(design,discovery,3,[5],42)
    stats,freq,paired=summaries(selections,candidates)
    assert dict(zip(stats.method,stats.feasible))=={"scDECODE":3,"pseudobulk":3,"CAMO":2,"singIST":2}
    assert len(freq)==48
    assert paired.loc[(paired.left=="scDECODE")&(paired.right=="CAMO"),"matched_pairs"].item()==1
    assert selections.loc[(selections.draw==2)&(selections.method=="CAMO"),"genes"].item()==""
    ranks=_priority_sets(genes,("fibroblasts",),members,pd.DataFrame(columns=EFFECTS),pd.DataFrame(columns=NATIVE))
    assert all(not values for values in ranks.values())
