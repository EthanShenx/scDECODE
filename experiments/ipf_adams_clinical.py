"""Reconcile the original donor-specific Adams Table S1 (pdftotext -layout)."""
import argparse
from pathlib import Path
import re

import pandas as pd


def key(s):
    m=re.fullmatch(r"(\d+)(C|I|CO)",s)
    return str(int(m.group(1)))+m.group(2) if m else s


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    qc=p.parse_args().root/"qc"
    doc=(qc/"clinical_sources/Adams_supp.txt").read_text()
    pattern=r"^\s*(\d+(?:CO|C|I))\s+(.+?)\s+(Male|Female)\s+(\d+)\s+(\w+)\s+(Yes|No)\s+(Control|IPF|COPD)\s*$"
    fields=["published_code","libraries","published_sex","published_age","race","tobacco","diagnosis"]
    table=pd.DataFrame([m.groups() for m in re.finditer(pattern,doc,re.M)],columns=fields)
    table["join_key"]=table.published_code.map(key)
    if len(table)!=78 or table.join_key.duplicated().any():
        raise ValueError("Incomplete or ambiguous Adams demographic table")
    manifest=pd.read_table(qc/"geo-libraries.tsv",dtype=str)
    m=manifest.loc[manifest.series.eq("GSE136831") & manifest.retention.eq("eligible"),
                   ["subject_id","arm","age","sex","annotation_subject_alias"]].drop_duplicates().copy()
    m["join_key"]=m.subject_id.str.split(":").str[-1].map(key)
    x=m.merge(table,on="join_key",how="left",validate="one_to_one")
    if x.diagnosis.isna().any():
        raise ValueError(f"Missing original Adams donors {x.loc[x.diagnosis.isna(),'subject_id'].to_list()}")
    x["age_agrees"]=x.age.astype(int)==x.published_age.astype(int)
    x["sex_agrees"]=x.sex==x.published_sex.str[0]
    if not ((x.diagnosis.eq("IPF"))==x.arm.eq("case")).all():
        raise ValueError("Adams diagnoses disagree")
    x["tobacco"]=x.tobacco.str.lower()
    x=x.rename(columns={"subject_id":"donor_id","age":"age_years"})
    x.to_csv(qc/"adams-clinical.tsv",sep="\t",index=False)
    print("Subjects",len(x),"age agreement",x.age_agrees.sum(),"sex agreement",x.sex_agrees.sum(),
          "tobacco by arm",x.groupby(["arm","tobacco"]).size().to_dict())
    print("Discrepant demographics",x.loc[~(x.age_agrees&x.sex_agrees),["donor_id","age_years","sex","published_age","published_sex"]].to_dict("records"))


if __name__=="__main__":
    main()
