"""Check an end-to-end discovery lock, covariate handling and raw-to-standardized outcomes."""
import json

import numpy as np
import pandas as pd
from scipy import sparse

from experiments.ipf_design import (DISCOVERY, REPLICATION, REPORTERS, NORMALIZERS, ANCHORS,
                                    cells_and_effects, make_design)


def test_discovery_lock_and_external_acquisition(tmp_path):
    root=tmp_path
    refs=root/"references/registry"
    refs.mkdir(parents=True)
    rng=np.random.default_rng(17)
    syms=sorted(set(sum((list(m) for m in REPORTERS),[])+NORMALIZERS+ANCHORS+[f"G{i}" for i in range(35)]))
    h=[f"ENSG{i:011d}" for i in range(1,len(syms)+1)]
    m=[f"ENSMUSG{i:011d}" for i in range(1,len(syms)+1)]
    registry=pd.DataFrame({"ortholog_id":h,"human":h,"mouse":m,"human_symbol":syms,"mouse_symbol":syms,
                           "human_symbol_unique":True,"mouse_symbol_unique":True})
    registry.to_csv(refs/"orthologs.tsv",sep="\t",index=False)
    members=[(f"PATH{p}",g,"mapped") for p in range(22) for g in rng.choice(h,20,replace=False)]
    pd.DataFrame(members,columns=["pathway","human_gene_id","status"]).to_csv(refs/"membership.tsv",sep="\t",index=False)
    clin=[]
    for series in (*DISCOVERY,*REPLICATION):
        cache=root/"analysis/cells"/series
        qc=root/"qc/cells"/series
        cache.mkdir(parents=True)
        qc.mkdir(parents=True)
        human=series in (DISCOVERY[0],REPLICATION[0])
        meta=[]
        assign=[]
        for arm in (0,1):
            for i in range(6):
                donor=f"{series}:{'VU' if i%2 else 'T'}{arm}_{i}"
                clin.append((series,donor,"eligible",45+5*(i%3),"F" if i%2 else "M"))
                for cell in ("macrophages","vascular endothelial"):
                    for n in range(27):
                        idx=len(meta)
                        barcode=f"b{idx}"
                        meta.append((donor,cell,cell,arm,"human" if human else "mouse",series,barcode))
                        assign.append((donor,cell,"case" if arm else "control",barcode,idx+1))
        raw=sparse.csr_matrix(rng.poisson(1.5,size=(len(meta),len(syms))))
        sparse.save_npz(cache/"counts.npz",raw)
        obs=pd.DataFrame(meta,columns=["donor_id","cell_type","state","condition","species","study","barcode"])
        obs["full_library_size"]=np.asarray(raw.sum(axis=1)).ravel()
        obs.to_csv(cache/"obs.tsv.gz",sep="\t",index=False)
        pd.DataFrame(assign,columns=["subject_id","cell_type","arm","barcode","column_index"]).to_csv(
            qc/"cell_assignments.tsv.gz",sep="\t",index=False)
        pd.DataFrame({"row_index":np.arange(len(syms))+1,"feature_id":h if human else m}).to_csv(
            cache/"features.tsv",sep="\t",index=False)
    pd.DataFrame(clin,columns=["series","subject_id","retention","age","sex"]).to_csv(root/"qc/geo-libraries.tsv",sep="\t",index=False)
    make_design(root)
    d=root/"analysis/design"
    assert json.loads((d/"discovery_design.json").read_text())["replication_cell_types"]==["macrophages","vascular endothelial"]
    cells_and_effects(root,"discovery")
    assert len(pd.read_table(root/"analysis/discovery/effects.tsv").method.unique())==2
    cells_and_effects(root,"replication")
    observed=pd.read_table(root/"analysis/replication/external_pathways.tsv")
    assert len(observed)==2*2*12*22
    assert np.isfinite(observed.value).all()
