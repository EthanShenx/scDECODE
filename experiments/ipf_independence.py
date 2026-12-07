"""Check cross-study biological-unit aliases and deposition identifiers from blinded metadata."""
import argparse
import gzip
import json
import re
from pathlib import Path

import pandas as pd


def associations(path):
    keys={}
    sample=None
    with gzip.open(path,"rt",errors="replace") as f:
        for line in f:
            if line.startswith("^SAMPLE = "):
                sample=line.strip().split(" = ",1)[1]
                keys[sample]=set()
            elif sample and line.startswith("!Sample_relation"):
                keys[sample].update(re.findall(r"\b(?:SAM[NED][A-Z]*\d+|[SED]R[RSX]\d+)\b",line))
    return keys


def audit(root):
    clinical=pd.read_table(root/"qc/geo-libraries.tsv",keep_default_na=False)
    records=[]
    groups={"GSE136831":"human","GSE135893":"human","GSE141259":"mouse","GSE234197":"mouse","GSE111664":"mouse"}
    for acc,sp in groups.items():
        ss=clinical[clinical.series.eq(acc)&clinical.retention.eq("eligible")]
        relations=associations(root/"intake"/acc/(acc+"_family.soft.gz"))
        if acc=="GSE234197":
            ss=clinical[clinical.sample_id.isin(["GSM7454030","GSM7454031","GSM7454032","GSM7454033"])]
        for row in ss.itertuples():
            subject=row.subject_id.removeprefix(acc+":").strip()
            for name,keys in (("deposition_id",relations.get(row.sample_id,set())),
                              ("library_accession",[row.sample_id]),("subject_code",[subject] if subject else [])):
                records.extend((sp,acc,name,key) for key in keys)
    records=pd.DataFrame(records,columns=["species","study","identifier_type","identifier"]).drop_duplicates()
    pairs=records.groupby(["species","identifier_type","identifier"]).study.agg(lambda x:"|".join(sorted(set(x)))).reset_index()
    parallel=pairs[pairs.study.str.contains(r"\|")].copy()
    dest=root/"qc/independence"
    dest.mkdir(parents=True,exist_ok=True)
    records.to_csv(dest/"identifiers.tsv",sep="\t",index=False)
    parallel.to_csv(dest/"potential_matches.tsv",sep="\t",index=False)
    meta={"cross_study_identifiers":len(parallel),"deposited_accession_collisions":int(parallel.identifier_type.ne("subject_code").sum()),
          "scope":"Exact author subject aliases, GSM and deposited sample/run relations; cross-study re-identification under unrelated clinical identifiers cannot be ruled out."}
    (dest/"summary.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    audit(p.parse_args().root)
