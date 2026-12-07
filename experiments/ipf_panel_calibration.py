"""Calibrate simultaneous squared-error contrasts in an identifiable submodel of the frozen panel task.

The simulation uses simulated reporter and panel acquisition in independent biological
units. Occupancy, log-variability and dependence have equal projected errors across
selectors. The mean family therefore gives the exact total error differences in
this submodel. A false-win violation falsifies a general uncertainty claim even in
this submodel. Passing these simulations alone cannot validate all molecular families.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta


def experiment(args):
    scenario, sizes, runs, draws, seed = args
    rng=np.random.default_rng(seed)
    names=("pseudobulk","CAMO","singIST","design_only")
    biases=np.ones(5)
    if scenario.startswith("single_tie"):
        biases[1:]=2.6
        biases[1]=-1.
    elif scenario.startswith("all_equal"):
        biases[1::2]=-1
    elif scenario.startswith("advantage"):
        biases[1:]=1.35 if "modest" in scenario else 2.3
    else:
        raise ValueError(scenario)
    true=biases[1:]**2-biases[0]**2
    contrasts=[]
    wins=0
    valid=0
    cover=0
    mean_width=np.zeros(4)
    for _ in range(runs):
        estimates=np.tile(biases,(draws+1,1))
        for i,n in enumerate(sizes):
            # Shared reporter aliquot and biologically correlated held-out panel predictions.
            reporters=rng.normal(size=n)
            if "skew" in scenario:
                reporters=(np.exp(.85*reporters)-np.exp(.85**2/2))/np.sqrt((np.exp(.85**2)-1)*np.exp(.85**2))
            if "hetero" in scenario:
                reporters*=2.8 if i==3 else .55
            predictor=rng.normal(size=(n,1))*.35+rng.normal(size=(n,4))*.15
            residual=reporters[:,None]-np.column_stack((predictor,np.zeros(n)))
            # Human case minus control minus mouse case plus mouse control.
            direction=(-1,1,1,-1)[i]
            estimates[0]+=direction*residual.mean(axis=0)
            selections=rng.multinomial(n,np.full(n,1/n),size=draws)
            estimates[1:]+=direction*(selections@residual)/n
        errors=estimates**2
        d=errors[:,1:]-errors[:,[0]]
        lo,hi=np.quantile(d[1:], [.05/8,1-.05/8],axis=0)
        wins+=int((lo>0).all())
        cover+=int(((lo<=true)&(true<=hi)).all())
        valid+=1
        mean_width+=hi-lo
        contrasts.append(d[0])
    alpha=.05
    upper=float(beta.ppf(1-alpha,wins+1,valid-wins)) if wins<valid else 1.
    return {"scenario":scenario,"runs":valid,"donor_draws_per_run":draws,
        "population_differences":dict(zip(names,true.tolist())),"all_four_wins":wins,
        "win_rate":wins/valid,"win_rate_one_sided_95_upper":upper,
        "joint_95_coverage":cover/valid,"mean_interval_widths":dict(zip(names,(mean_width/valid).tolist())),
        "mean_observed_differences":dict(zip(names,np.mean(contrasts,axis=0).tolist()))}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--runs",type=int,default=2000)
    p.add_argument("--draws",type=int,default=2000)
    p.add_argument("--workers",type=int,default=6)
    opt=p.parse_args()
    # Use actual pre-unblinding donor counts after panel acquisition eligibility. Cases are coded 1.
    d=opt.root/"analysis/design"
    if (d/"design.lock.json").exists():
        profiles=pd.read_table(d/"replication_profiles.tsv")
        cells=json.loads((d/"roles.json").read_text())["states"]
    else:
        from experiments.ipf_design import DISCOVERY, REPLICATION, TYPES, metadata
        meta=pd.concat([metadata(opt.root,s) for s in (*DISCOVERY,*REPLICATION)],ignore_index=True)
        n=meta[meta.cells.ge(20)].groupby(["cell_type","study","condition"]).donor_id.nunique()
        cells=[c for c in TYPES if len(n.loc[c])==8 and n.loc[c].min()>=3]
        profiles=meta[meta.study.isin(REPLICATION)]
    cover=profiles[profiles.cell_type.isin(cells)&profiles.cells.ge(24)]
    nums=cover.groupby(["species","condition","cell_type"]).donor_id.nunique()
    ns=[int(nums.loc[sp,arm].min()) for sp in ("human","mouse") for arm in (0,1)]
    scenarios=["all_equal","all_equal_hetero","single_tie_hetero","single_tie_hetero_skew",
               "advantage_modest","advantage_strong"]
    with ProcessPoolExecutor(opt.workers) as workers:
        output=list(workers.map(experiment,[(s,ns,opt.runs,opt.draws,730010+i) for i,s in enumerate(scenarios)]))
    nulls=[r for r in output if not r["scenario"].startswith("advantage")]
    result={"scope":"Exact mean-family submodel, fixed occupancy and shared remaining molecular coordinates",
            "conservative_replication_arm_counts":dict(zip(("human_control","human_case","mouse_control","mouse_case"),ns)),
            "false_win_bound_rule":.06,"null_submodel_pass":all(r["win_rate_one_sided_95_upper"]<=.06 for r in nulls),
            "scenarios":output,"unrestricted_molecular_calibration":"not_validated_by_mean_submodel"}
    out=opt.root/"analysis/calibration"
    out.mkdir(exist_ok=True,parents=True)
    (out/"panel_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
