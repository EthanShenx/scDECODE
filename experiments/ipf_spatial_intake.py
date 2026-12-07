"""Stage the independent Visium studies on the designated benchmark server.

Download only public processed expression data and specimen/ROI metadata.
Usage: python -m experiments.ipf_spatial_intake ROOT/qc/orthogonal_sources
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import h5py
import pandas as pd


def records(obj):
    if isinstance(obj, dict):
        if "path" in obj:
            yield obj
        for v in obj.values():
            yield from records(v)
    if isinstance(obj, list):
        for v in obj:
            yield from records(v)


def registry(base):
    published = pd.read_csv(base/"hs_visium_metadata.tsv",sep="\t")
    root = "https://www.ebi.ac.uk/biostudies/files/E-MTAB-14121/"
    human = []
    for rec in records(json.loads((base/"E-MTAB-14121.json").read_text())):
        name = rec["path"]
        if name.endswith("__filtered_feature_bc_matrix.h5"):
            slide = name.split("__")[0]
            human.append(dict(species="human", slide=slide, name=name,url=root+name,size=int(rec["size"])))
    if len(human)!=len(published) or {x["slide"] for x in human}!=set(published.sample_id):
        raise ValueError("Human filtered Visium matrices and author sections disagree")
    mouse = []
    with gzip.open(base/"GSE267904_family.soft.gz","rt") as f:
        for line in f:
            if line.startswith("!Sample_supplementary_file_"):
                url=line.rstrip().split(" = ",1)[1].replace("ftp://","https://")
                name=url.rsplit("/",1)[1]
                if name.endswith(("_features.tsv.gz","_barcodes.tsv.gz","_matrix.mtx.gz")):
                    slide=name.split("_")[1]
                    mouse.append(dict(species="mouse",slide=slide,name=name,url=url,size=0))
    expected = pd.read_csv(base/"mm_visium_metadata.tsv",sep="\t")
    if len(mouse)!=3*len(expected) or {x["slide"] for x in mouse}!=set(expected.sample_id):
        raise ValueError("Mouse RNA files and author sections disagree")
    return [*human,*mouse]


def fetch(rec, base):
    target=base/"expression"/rec["name"]
    temp=target.with_name(target.name+".part")
    if not target.exists():
        # Both protocols are officially exposed by the same archive. The
        # BioStudies HTTPS entry point sometimes redirects to a slow TLS
        # endpoint. Retain byte ranges across transfer retries.
        if rec["species"]=="human":
            direct="ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/121/E-MTAB-14121/Files/"+rec["name"]
            urls=["http://"+direct,rec["url"],"https://"+direct]
        else:
            urls=[rec["url"],rec["url"].replace("https://","http://")]
        for attempt in range(15):
            if rec["size"] and temp.exists() and temp.stat().st_size == rec["size"]:
                break
            cmd=["curl","-fsSL","--connect-timeout","12","--max-time","140","-C","-","-o",str(temp),urls[attempt%len(urls)]]
            outcome=subprocess.run(cmd,check=False)
            if outcome.returncode==0:
                break
            if outcome.returncode==33 and temp.exists():
                temp.unlink()
        if not temp.exists() or (rec["size"] and temp.stat().st_size!=rec["size"]):
            raise OSError(f"Incomplete spatial input {rec['name']}")
        if rec["species"]=="human":
            with h5py.File(temp,"r") as h:
                assert "matrix/data" in h and "matrix/features/id" in h
        else:
            with gzip.open(temp,"rb") as stream:
                while stream.read(2**20):
                    pass
        temp.replace(target)
    with target.open("rb") as stream:
        hashed=hashlib.file_digest(stream,"sha256").hexdigest()
    return {**rec,"bytes":target.stat().st_size,"sha256":hashed}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    (args.base/"expression").mkdir(exist_ok=True)
    items=registry(args.base)
    # Start both organisms together; record all expected files even if an
    # individual archive is temporarily unreachable.
    human=[x for x in items if x["species"]=="human"]
    mouse=[x for x in items if x["species"]=="mouse"]
    items=[item for i in range(max(len(human),len(mouse))) for batch in (human,mouse) for item in batch[i:i+1]]
    print(f"Staging {len(items)} processed expression files",flush=True)
    verified, failures=[],[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(fetch,row,args.base):row for row in items}
        for future in as_completed(jobs):
            try:
                verified.append(future.result())
            except (OSError,ValueError) as err:
                failures.append({**jobs[future],"error":str(err)})
            if (len(verified)+len(failures))%8==0:
                print("Verified",len(verified),"failed",len(failures),flush=True)
    pd.DataFrame(verified).to_csv(args.base/"expression_files.tsv",sep="\t",index=False)
    if failures:
        pd.DataFrame(failures).to_csv(args.base/"unavailable_expression_files.tsv",sep="\t",index=False)
        raise OSError(f"{len(failures)} spatial expression files are incomplete")
    print("Verified",len(verified),"files",flush=True)


if __name__=="__main__":
    main()
