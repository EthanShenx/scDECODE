"""Archive exact discovery-only ridge maps and score donor residuals with the archived coefficients."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ipf_panels import _support_pair, load_aliquots, roles_schema
from scdecode.panels import _fit_reporters
from scdecode.reporters import _input, _study_design


def prepare(path, lock, seed):
    roles=lock["roles"]
    schema,candidates,modules=roles_schema(roles)
    return schema, _support_pair(load_aliquots(path,roles,schema,seed=seed,layer=lock["layer"]),
                                schema,len(candidates),()), sum((list(m) for m in modules),[])


def coordinates(a,b,schema,genes,target,k):
    xidx=sorted(schema.genes.index(g) for g in genes)
    edges=[i for i,edge in enumerate(schema.edges) if set(edge)<=set(xidx)]
    target_edges=[i for i,edge in enumerate(schema.edges) if set(edge)<=set(target)]
    x=_input(a,schema,k,xidx,edges)
    y=np.column_stack((b.mean[:,k,target],b.log_sd[:,k,target],b.dependence[:,k,target_edges]))
    keep=np.isfinite(x).all(axis=1)&np.isfinite(y).all(axis=1)
    return a.obs.loc[keep].reset_index(drop=True),x[keep],y[keep]


def run(args):
    lock=json.loads(args.lock.read_text())
    schema,(a,b),target=prepare(args.discovery,lock,lock["seed"])
    archive=args.archive
    models={}
    rows=[]
    if args.test:
        with args.discovery.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=lock["discovery_sha256"]:
                raise ValueError("Changed discovery input")
        with np.load(archive,allow_pickle=False) as f:
            models={name:f[name] for name in f.files}
        _,(at,bt),_=prepare(args.test,lock,args.seed)
    elif archive.exists():
        raise FileExistsError(archive)
    for entry in lock["panels"]:
        if entry["status"]!="frozen":
            continue
        for k,(cell,state) in enumerate(schema.flat_states):
            name=f'{entry["method"]}_{entry["budget"]}_{k}'
            obs,x,y=coordinates(a,b,schema,entry["genes"],target,k)
            train,_=_study_design(obs,obs,())
            if not len(obs) or np.linalg.matrix_rank(train)<4:
                continue
            dx,nx=train.shape[1],x.shape[1]
            if not args.test:
                # Probing the native linear map on basis vectors recovers its complete coefficients.
                basis=np.eye(dx+nx)
                groups=tuple(zip(obs.species,obs.donor_id))
                native_design=np.column_stack((np.ones(len(train)),train))
                # Native reconstruct_reporters adds an intercept to the saturated group indicators.
                # In the probes it equals the sum of the indicator coordinates on their linear span.
                probes=np.column_stack((basis[:,:dx].sum(axis=1),basis[:,:dx]))
                null,pred=_fit_reporters(x,y,native_design,basis[:,dx:],probes,groups,lock["alpha"])
                n,p=_fit_reporters(x,y,native_design,x,native_design,groups,lock["alpha"])
                if not (np.allclose(train@null[:dx],n) and np.allclose(np.column_stack((train,x))@pred,p)):
                    raise ValueError("Archived coefficients disagree with native ridge predictions")
                models[name+"_null"]=null[:dx]
                models[name+"_model"]=pred
            elif not entry["method"].startswith("random_"):
                test_obs,x_test,y_test=coordinates(at,bt,schema,entry["genes"],target,k)
                _,test_mat=_study_design(obs,test_obs,())
                null=test_mat @ models[name+"_null"]
                pred=np.column_stack((test_mat,x_test)) @ models[name+"_model"]
                for row,truth,baseline,estimate in zip(test_obs.itertuples(),y_test,null,pred):
                    rows.append({"method":entry["method"],"budget":entry["budget"],"cell_type":cell,
                                 "species":row.species,"donor_id":row.donor_id,"condition":row.condition,
                                 "coordinates":len(truth),"reporter_mse":np.mean((estimate-truth)**2),
                                 "design_mse":np.mean((baseline-truth)**2)})
    if args.test:
        pd.DataFrame(rows).to_csv(args.output,index=False,sep="\t")
    else:
        np.savez_compressed(archive,**models)
        print(f"Archived {len(models)//2} state- and selector-specific ridge decoders",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("discovery","lock","archive","test","output"):
        p.add_argument("--"+arg,type=Path,required=arg in {"discovery","lock","archive"})
    p.add_argument("--seed",type=int,default=43)
    run(p.parse_args())
