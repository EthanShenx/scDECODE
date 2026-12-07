"""Cross-check independent sparse cell conversion against the original pseudobulk aggregation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def check(root):
    results={}
    for series in ("GSE136831","GSE141259","GSE135893"):
        cc=root/"analysis/cells"/series
        pb=root/"derived"/series
        profile=pd.read_table(pb/"profiles.tsv")
        obs=pd.read_table(cc/"obs.tsv.gz")
        fields=["donor_id","arm","cell_type"]
        ri=pd.MultiIndex.from_frame(profile[fields]).get_indexer(pd.MultiIndex.from_frame(obs[fields]))
        if (ri<0).any():
            raise ValueError(f"Unmatched donor groups in {series}")
        counts=sparse.load_npz(cc/"counts.npz")
        agg=sparse.csr_matrix((np.ones(len(ri),dtype=np.int64),(ri,np.arange(len(ri)))),
                              shape=(len(profile),len(ri))) @ counts
        original=sparse.load_npz(pb/"counts.npz")
        difference=agg-original
        difference.eliminate_zeros()
        if difference.nnz or not np.array_equal(np.asarray(agg.sum(axis=1)).ravel(),profile.full_library_size):
            raise ValueError(f"Independent count aggregators disagree in {series}")
        a=pd.read_table(cc/"features.tsv").fillna("")
        b=pd.read_table(pb/"features.tsv").fillna("")
        if not a.equals(b):
            raise ValueError(f"Feature axes differ in {series}")
        results[series]={"cells":len(obs),"profiles":len(profile),"features":len(a),"mismatched_coordinates":0,
                         "count_mass":int(agg.sum())}
        del counts, agg, original
    out=root/"qc/independent-count-check.json"
    out.write_text(json.dumps(results,indent=2)+"\n")
    print(results,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    check(p.parse_args().root)
