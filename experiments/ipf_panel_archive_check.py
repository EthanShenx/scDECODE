"""Rebuild held-out reporter contrasts using archived ridge coefficients."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ipf_decoders import coordinates, prepare
from experiments.ipf_panels import CORE, roles_schema
from scdecode.core import Schema
from scdecode.estimate import fit
from scdecode.reporters import UNIT_KEYS, _effects, _study_design
from scdecode.summaries import DonorSummaries


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def reporter_copy(summary, genes, edges):
    return DonorSummaries(summary.obs, summary.counts, summary.mean[:,:,genes].copy(),
                          summary.log_sd[:,:,genes].copy(), summary.dependence[:,:,edges].copy())


def main(root, seeds):
    discovery = root/"analysis/discovery"
    results = root/"analysis/results"
    out = results/"panel_archive_check"
    out.mkdir(parents=True,exist_ok=True)
    lockpath, archive = discovery/"panel_lock.json", discovery/"ridge_coefficients.npz"
    checksums = {Path(line.split(maxsplit=1)[1]).resolve():line.split()[0]
                 for line in (discovery/"prediction-lock.sha256").read_text().splitlines()}
    if any(digest(p) != checksums.get(p.resolve()) for p in (lockpath, archive)):
        raise ValueError("Frozen coefficient archive or panel lock changed")
    lock = json.loads(lockpath.read_text())
    if digest(discovery/"panels.h5ad") != lock["discovery_sha256"]:
        raise ValueError("Discovery panel data changed")
    schema, (_, bt), reporters = prepare(discovery/"panels.h5ad", lock, lock["seed"])
    _, _, modules = roles_schema(lock["roles"])
    gene_idx = {g:i for i,g in enumerate(reporters)}
    edges = [i for i,edge in enumerate(schema.edges) if set(edge) <= set(reporters)]
    train = reporter_copy(bt,reporters,edges)
    supported = []
    for k in range(len(schema.flat_states)):
        valid = np.isfinite(train.mean[:,k]).all(axis=1)
        counts = train.obs[valid].groupby(["species","condition"]).donor_id.nunique()
        supported.append(all(counts.get((s,arm),0) >= 3 for s in ("human","mouse") for arm in (0,1)))
    target = Schema(schema.types,schema.states,tuple(schema.genes[g] for g in reporters),
                    tuple(tuple(gene_idx[g] for g in m) for m in modules),tuple(supported))
    cov = tuple(lock["roles"].get("covariates",()))
    if cov:
        raise ValueError("Archived decoder checker expects the registered saturated species/arm design")
    fitted = fit(train,target,covariates=cov,min_donors=3,references=(.5,))
    selectors = [p for p in lock["panels"] if p["method"] in CORE and p["status"]=="frozen"]
    n = len(reporters)
    with np.load(archive,allow_pickle=False) as models:
        for seed in seeds:
            location = results/("panels" if seed == lock["seed"]+1 else f"panels_split_{seed}")
            scored = pd.read_csv(location/"panels.tsv",sep="\t").set_index(["method","budget"])
            _, (a,b), _ = prepare(root/"analysis/replication/panels.h5ad",lock,seed)
            ids = pd.MultiIndex.from_frame(b.obs[list(UNIT_KEYS)])
            if not ids.is_unique:
                raise ValueError("Duplicated validation donor/arm")
            check_rows, donor_rows = [], []
            for p in selectors:
                method,budget = p["method"],p["budget"]
                actual = scored.loc[(method,budget)]
                if actual.status != "scored":
                    raise ValueError(f"Unexpected unsupported core panel {method}, {budget} in split {seed}")
                truth = reporter_copy(b,reporters,edges)
                baseline = reporter_copy(b,reporters,edges)
                predicted = reporter_copy(b,reporters,edges)
                for k,(cell,state) in enumerate(schema.flat_states):
                    if not supported[k]:
                        continue
                    meta,x,y = coordinates(a,b,schema,p["genes"],reporters,k)
                    train_meta = train.obs[np.isfinite(train.mean[:,k]).all(axis=1)]
                    _, design = _study_design(train_meta,meta,cov)
                    label = f"{method}_{budget}_{k}"
                    null = design @ models[label+"_null"]
                    pred = np.column_stack((design,x)) @ models[label+"_model"]
                    loc = ids.get_indexer(pd.MultiIndex.from_frame(meta[list(UNIT_KEYS)]))
                    if (loc<0).any():
                        raise ValueError("Archived donor prediction cannot be aligned")
                    missing = ~np.isin(np.arange(len(ids)),loc)
                    for obj in (truth,baseline,predicted):
                        for field in (obj.mean,obj.log_sd,obj.dependence):
                            field[missing,k] = np.nan
                    for obj,reconstructed in ((baseline,null),(predicted,pred)):
                        obj.mean[loc,k] = reconstructed[:,:n]
                        obj.log_sd[loc,k] = reconstructed[:,n:2*n]
                        obj.dependence[loc,k] = reconstructed[:,2*n:]
                    for unit, err, base_err in zip(meta.itertuples(), ((y-pred)**2).mean(axis=1),
                                                   ((y-null)**2).mean(axis=1)):
                        donor_rows.append((method,budget,cell,unit.species,unit.donor_id,unit.condition,err,base_err))
                result = _effects(truth,baseline,predicted,fitted,study="study",covariates=cov,
                                  min_donors=3,reference_weight=.5)["overall"]
                for label, field in (("E","prediction_error"),("E0","baseline_error"),("gain","relative_improvement")):
                    reconstructed = result[field]
                    reported = actual[label]
                    if not np.isclose(reconstructed,reported,rtol=1e-8,atol=1e-10):
                        raise ValueError(f"Frozen decoder differs in split {seed} for {method}/{budget}/{label}: {reconstructed} vs {reported}")
                    check_rows.append((seed,method,budget,label,reported,reconstructed))
            if seed == lock["seed"]+1:
                keys = ["method","budget","cell_type","species","donor_id","condition"]
                reported = pd.read_csv(results/"panel_donor_errors.tsv",sep="\t").set_index(keys).sort_index()
                restored = pd.DataFrame(donor_rows,columns=keys+["reporter_mse","design_mse"]).set_index(keys).sort_index()
                if (not restored.index.equals(reported.index) or
                    not np.allclose(restored,reported[restored.columns],rtol=1e-8,atol=1e-10)):
                    raise ValueError("Archived per-donor residual errors differ from the primary donor-error file")
            verified = pd.DataFrame(check_rows,columns=["test_seed","method","budget","metric","reported","archived"])
            path = out/f"split_{seed}.tsv"
            temporary = path.with_suffix(".tsv.part")
            verified.to_csv(temporary,sep="\t",index=False)
            temporary.replace(path)
            print(f"Verified split {seed}: {len(selectors)} core panels, {len(verified)} aggregate checks, "
                  f"{len(donor_rows)} donor-state predictions. Maximum absolute difference "
                  f"{(verified.archived-verified.reported).abs().max():.3g}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,default=[43,44,45])
    args=parser.parse_args()
    main(args.root,args.seeds)
