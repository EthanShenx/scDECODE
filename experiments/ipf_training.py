"""Pair native discovery refits with the exact fitted-mean and direct donor refits on the same draws."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.ipf_design import read, save, write_json
from experiments.ipf_rankings import METHODS, _ranking
from scdecode.estimate import UnsupportedDesign, adjusted_design


def paired(root):
    d=root/"analysis/design"
    discovery=root/"analysis/discovery"
    bootstrap=discovery/"native_stability"
    out=root/"analysis/results/discovery_stability"
    out.mkdir(exist_ok=True,parents=True)
    unit=read(d/"discovery_profiles.tsv")
    spec=json.loads((d/"discovery_design.json").read_text())
    weights=read(d/"weights.tsv")
    gene_file=np.load(d/"discovery_gene_logcpm.npz")
    genes=pd.Index(gene_file["genes"])
    includes={p:(genes.get_indexer(g.gene),g.weight.to_numpy()) for p,g in weights.groupby("pathway")}
    vectors={}
    cells=spec["cell_types"]
    for sp in ("human","mouse"):
        for c in cells:
            m=read(discovery/f'{sp}_{c.replace(" ","_")}_donor_means.tsv.gz').set_index("donor_id")
            block=unit.loc[unit.species.eq(sp)&unit.cell_type.eq(c)]
            pdvals=pd.DataFrame(gene_file["values"][block.profile_index.to_numpy()],index=block.donor_id,columns=genes)
            for name,tab in (("scDECODE",m.loc[:,genes]),("pseudobulk",pdvals)):
                vectors[sp,c,name]=pd.DataFrame({p:tab.to_numpy()[:,idx]@w for p,(idx,w) in includes.items()},index=tab.index)
    schedule=read(bootstrap/"draw_donors.tsv")
    if set(schedule.draw.unique())!=set(range(1,201)):
        raise ValueError("Expected the frozen schedule of 200 discovery donor resamples")
    point=read(discovery/"scores.tsv").pivot(index=["cell_type","pathway"],columns="method",values="score")
    native_key=["cell_type","pathway","method"]
    expected=pd.MultiIndex.from_tuples([(c,p,m) for c,p in point.index for m in ("CAMO","singIST")],names=native_key)
    results=[]
    agreement=[]
    for draw,b in schedule.groupby("draw"):
        effects={}
        for (sp,c,method),vals in vectors.items():
            meta=unit[unit.species.eq(sp)&unit.cell_type.eq(c)].rename(columns={"donor_id":"source_donor_id"})
            copies=b.loc[b.species.eq(sp)].merge(meta,on=["source_donor_id","species","condition","study"],how="inner")
            try:
                design=adjusted_design(copies,covariates=spec["covariates"][sp],min_donors=3)
                gap=(design.weights[1]-design.weights[0]) @ vals.loc[copies.iloc[design.rows].source_donor_id].to_numpy()
            except UnsupportedDesign:
                gap=np.full(len(vals.columns),np.nan)
            effects[sp,c,method]=pd.Series(gap,index=vals.columns)
        nt=bootstrap/f"draw-{draw:04d}"/"native.tsv"
        native=read(nt)
        actual=pd.MultiIndex.from_frame(native[native_key])
        if not actual.is_unique or len(actual)!=len(expected) or len(expected.difference(actual)):
            raise ValueError(f"Incomplete native response table for discovery draw {draw}")
        for c in cells:
            table=pd.DataFrame({method:abs(effects["human",c,method]-effects["mouse",c,method]) for method in ("scDECODE","pseudobulk")})
            for name in ("CAMO","singIST"):
                n=native.loc[native.cell_type.eq(c)&native.method.eq(name)].set_index("pathway").value
                table[name]=n if name=="CAMO" else (n-100).abs()
            for method in METHODS[1:]:
                t=table[["scDECODE",method]].dropna()
                value=spearmanr(t.iloc[:,0],t.iloc[:,1]).statistic if len(t)>=20 and (t.nunique()>=2).all() else np.nan
                fixed_index=point.loc[c,["scDECODE",method]].dropna().index
                fixed=table.reindex(fixed_index)[["scDECODE",method]]
                fixed_rho=(spearmanr(fixed.iloc[:,0],fixed.iloc[:,1]).statistic
                           if len(fixed)>=20 and fixed.notna().all().all() and (fixed.nunique()>=2).all() else np.nan)
                agreement.append({"draw":draw,"cell_type":c,"comparator":method,"rho":value,"shared":len(t),
                                  "fixed_point_shared":len(fixed),"rho_fixed":fixed_rho})
            results.append(table.rename_axis("pathway").reset_index().assign(draw=draw,cell_type=c,native_available=nt.exists()))
    result=pd.concat(results)
    save(result,out/"training_scores.tsv.gz")
    a=pd.DataFrame(agreement)
    save(a,out/"agreements.tsv")
    macro=a.pivot(index=["draw","comparator"],columns="cell_type",values="rho").mean(axis=1,skipna=False)
    fixed_macro=a.pivot(index=["draw","comparator"],columns="cell_type",values="rho_fixed").mean(axis=1,skipna=False)
    oms=[]
    for name in METHODS[1:]:
        v=macro.xs(name,level="comparator").dropna()
        lo,hi=np.quantile(v,[.05/4,1-.05/4]) if len(v)>=.9*schedule.draw.nunique() else (np.nan,np.nan)
        fixed=fixed_macro.xs(name,level="comparator").dropna()
        fl,fh=np.quantile(fixed,[.05/4,1-.05/4]) if len(fixed)>=.9*schedule.draw.nunique() else (np.nan,np.nan)
        oms.append({"comparator":name,"draws_valid":len(v),"draws_scheduled":schedule.draw.nunique(),"lower":lo,"upper":hi,
                    "fixed_target_draws_valid":len(fixed),"fixed_target_lower":fl,"fixed_target_upper":fh})
    save(pd.DataFrame(oms),out/"agreement_intervals.tsv")
    # The four primary scores have already been signed and locked before the replication data are accessed.
    external=root/"analysis/results/rankings/targets.tsv"
    if external.exists():
        target=read(external).set_index(["cell_type","pathway"]).target
        rows=[]
        for draw,t in result.groupby("draw"):
            y=target.reindex(pd.MultiIndex.from_frame(t[["cell_type","pathway"]])).to_numpy()
            m=_ranking(t.loc[:,list(METHODS)].to_numpy(),y,t.cell_type.to_numpy(),20)
            m["draw"]=draw
            rows.append(m)
        save(pd.concat(rows),out/"training_variation_accuracy.tsv.gz")
    write_json({"scheduled":int(schedule.draw.nunique()),"native_draws_present":int(result.groupby("draw").native_available.first().sum()),
                "inferential_scope":"Discovery refit stability; coverage of agreement intervals requires separate calibration."},out/"summary.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    paired(p.parse_args().root)
