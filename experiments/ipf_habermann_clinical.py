"""Reconcile the original Habermann Table S2 with GEO eligible donor IDs."""
import argparse
from pathlib import Path

import pandas as pd


def reconcile(table, identifiers):
    cols={"Age":"age_years","Gender":"sex","Tobacco":"tobacco","Processing_site":"processing_site"}
    labels={"Y":"yes","N":"no","F":"female","M":"male"}
    eligible=identifiers.loc[identifiers.manifest_status.eq("eligible"),["source_sample","subject_id","arm"]].drop_duplicates()
    if eligible.source_sample.duplicated().any() or eligible.subject_id.duplicated().any():
        raise ValueError("Malformed GEO donor registry.")
    table=table.loc[table.Sample_Name.isin(eligible.source_sample)].copy()
    joined=eligible.merge(table,left_on="source_sample",right_on="Sample_Name",how="left",validate="one_to_many")
    if joined.Sample_Name.isna().any() or not ((joined.arm=="case")==(joined.Diagnosis=="IPF")).all():
        raise ValueError("Subject or diagnosis differs between the publication and GEO.")
    out=[]
    for (code,donor,arm),group in joined.groupby(["source_sample","subject_id","arm"],sort=True):
        rec={"donor_id":donor,"arm":arm,"source_libraries":len(group)}
        for source,target in cols.items():
            values=set(group[source].dropna().astype(str))-{"Unknown",""}
            rec[target]=next(iter(values)) if len(values)==1 else None
            rec[target+"_status"]="conflict" if len(values)>1 else "observed" if values else "missing"
        expected="Vanderbilt" if code.startswith("VU") else "TGen" if code.startswith("T") else ""
        rec["site_prefix_agrees"]=expected==rec["processing_site"]
        rec["age_years"]=float(rec["age_years"]) if rec["age_years"] is not None else None
        for tag in ("sex","tobacco"):
            if rec[tag] is not None:
                rec[tag]=labels[rec[tag]]
        out.append(rec)
    return pd.DataFrame(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    qc=args.root/"qc"
    answer=reconcile(pd.read_csv(qc/"clinical_sources/Habermann_TableS2.csv"),
                     pd.read_table(qc/"cells/GSE135893/source_ids.tsv"))
    answer.to_csv(qc/"habermann-clinical.tsv",sep="\t",index=False)
    print("Site agreement",answer.site_prefix_agrees.sum(),"/",len(answer))
    print("Full-case support",answer.dropna(subset=["age_years","sex","tobacco","processing_site"]).groupby("arm").size().to_dict())


if __name__=="__main__":
    main()
