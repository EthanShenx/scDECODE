"""One donor per animal in the secondary Aran GSE111664 mouse sensitivity.

Use original per-GSM Drop-seq DGE integer matrices, GEO library manifest, and
the Fig. 2 annotation export from ipf_aran_metadata.R. Require agreement of
blood endothelial and myeloid subtyping as documented below. Broad epithelial
labels cannot identify AT2. Library suffixes on the two Control_1 libraries
are technical replicates. The donor-qualified cell barcode must match a single
RNA column, including across these libraries; ambiguous matches are excluded.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import gzip
import io
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse


TYPES = ["fibroblasts", "AT2", "macrophages", "vascular endothelial"]


def label(row):
    if row.main_label == "Fibroblasts":
        return "fibroblasts"
    if row.main_label == "Endothelial cells" and row.fine_label == "Endothelial cells (BEC)":
        return "vascular endothelial"
    if (row.main_label == "Macrophages" and row.myeloid_label in {"AM", "IM1", "IM2", "IM3"}
            and str(row.cluster) in {"0", "1", "2", "7"}):
        return "macrophages"
    return ""


@contextmanager
def dge(archive, member):
    with archive.extractfile(member) as raw, gzip.GzipFile(fileobj=raw) as gz, io.TextIOWrapper(gz) as text:
        yield text


def run(args, output):
    manifest = pd.read_csv(args.manifest, sep="\t")
    libs = manifest.loc[(manifest.series == "GSE111664") & (manifest.retention == "eligible")]
    if libs.sample_id.duplicated().any() or len(libs.subject_id.unique()) != 9:
        raise ValueError("Aran must have nine unique eligible animals and no duplicate GSM entries.")
    meta = pd.read_csv(args.labels, sep="\t", dtype=str)
    if meta.cell_id.duplicated().any() or meta[["orig_ident", "cell_id", "main_label"]].isna().any().any():
        raise ValueError("Incomplete or duplicated author cell identities.")
    meta["donor"] = "GSE111664:" + meta.orig_ident.str.casefold()
    if set(meta.donor) != set(libs.subject_id):
        raise ValueError(f"Published IDs do not agree with GEO animals: {set(meta.donor).symmetric_difference(libs.subject_id)}")
    # R's make.unique() appended numeric suffixes to repeated raw sequences
    # across libraries. Remove only this suffix, then require donor-qualified
    # one-to-one reconciliation. Never infer the library from suffix order.
    meta["barcode"] = meta.cell_id.str.replace(r"\.\d+$", "", regex=True)
    meta["cell_type"] = [label(r) for r in meta.itertuples()]
    collisions = set(meta.loc[meta.duplicated(["donor", "barcode"], keep=False), ["donor", "barcode"]]
                     .itertuples(index=False, name=None))
    units = {r.sample_id: r for r in libs.itertuples()}
    raw = defaultdict(list)
    headers, members = {}, {}
    cells, raw_barcodes, feature_sets, blocks, totals = [], 0, [], [], Counter()
    statuses = Counter()
    with tarfile.open(args.archive) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            gsm = Path(member.name).name.split("_", 1)[0]
            if gsm not in units or gsm in members:
                raise ValueError(f"Unexpected raw DGE member {member.name}")
            with dge(tar, member) as stream:
                columns = stream.readline().rstrip("\r\n").split("\t")
            if columns[0] != "GENE" or len(columns) != len(set(columns)):
                raise ValueError(f"{gsm}: malformed or duplicated original matrix columns.")
            members[gsm], headers[gsm] = member, columns
            raw_barcodes += len(columns)-1
            for j, barcode in enumerate(columns[1:], 1):
                raw[units[gsm].subject_id, barcode].append((gsm, j))
        if set(members) != set(units):
            raise ValueError("Missing original GSM matrix.")
        for row in meta.itertuples():
            key = (row.donor, row.barcode)
            hits = raw.get(key, [])
            if key in collisions or len(hits) > 1:
                statuses["ambiguous_donor_barcode"] += 1
                continue
            if not hits:
                statuses["unmatched_donor_barcode"] += 1
                continue
            if not row.cell_type:
                statuses["outside_target_or_unresolved_label"] += 1
                continue
            statuses["retained"] += 1
            gsm, j = hits[0]
            cells.append(dict(series="GSE111664", sample_id=gsm, column_index=j, barcode=row.barcode,
                              author_cell=row.cell_id, subject_id=row.donor, arm=units[gsm].arm,
                              cell_type=row.cell_type, source_label=row.main_label, fine_label=row.fine_label))
        assigned = pd.DataFrame(cells)
        if assigned.empty or assigned.duplicated(["sample_id", "column_index"]).any():
            raise ValueError("No unique retained RNA assignments.")
        for gsm, member in members.items():
            selected = assigned.loc[assigned.sample_id.eq(gsm)].reset_index(drop=True)
            labels = sorted(selected.cell_type.unique())
            genes, values = [], []
            denominator = 0
            with dge(tar, member) as stream:
                reader = pd.read_csv(stream, sep="\t", usecols=["GENE", *selected.barcode], chunksize=256,
                                     dtype={"GENE":str, **dict.fromkeys(selected.barcode, np.int64)})
                for chunk in reader:
                    x = chunk[selected.barcode.tolist()].to_numpy(dtype=np.int64)
                    if (x < 0).any() or (x.size and int(x.max())*x.size > np.iinfo(np.int64).max):
                        raise ValueError("Unsupported count range.")
                    denominator += int(x.sum())
                    genes.extend(chunk.GENE)
                    if labels:
                        values.append(np.column_stack([x[:, selected.cell_type.eq(t)].sum(axis=1) for t in labels]))
            if len(genes) != len(set(genes)) or any(pd.isna(g) for g in genes):
                raise ValueError(f"Invalid original gene IDs in {gsm}.")
            feature_sets.append(set(genes))
            if labels:
                values = np.vstack(values)
                if int(values.sum()) != denominator:
                    raise ValueError(f"{gsm}: aggregate mass mismatch.")
                table = pd.DataFrame(values, index=genes, columns=pd.MultiIndex.from_tuples([
                    (units[gsm].subject_id, t) for t in labels], names=["donor_id", "cell_type"]))
                blocks.append(table)
            totals[gsm] = denominator
    genes = sorted(set.union(*feature_sets))
    # Missing source rows carry zero deposited counts. Track occurrence in
    # every source matrix for optional common-feature restrictions.
    combined = pd.concat([x.reindex(genes, fill_value=0) for x in blocks], axis=1).T
    by_donor = combined.groupby(level=["donor_id", "cell_type"], sort=True).sum()
    counts = sparse.csr_matrix(by_donor.to_numpy(dtype=np.int64))
    sizes = np.asarray(counts.sum(axis=1)).ravel()
    if int(sizes.sum()) != sum(totals.values()):
        raise ValueError("Count mass was lost while combining technical replicates.")
    observed = assigned.groupby(["subject_id", "cell_type"]).size()
    status = libs[["subject_id", "arm"]].drop_duplicates().merge(pd.DataFrame({"cell_type":TYPES}), how="cross")
    status["cells"] = [int(observed.get((r.subject_id, r.cell_type), 0)) for r in status.itertuples()]
    status["meets_min_cells"] = status.cells.ge(20)
    profiles = by_donor.index.to_frame(index=False)
    profiles = profiles.merge(status.rename(columns={"subject_id":"donor_id"}), on=["donor_id", "cell_type"], validate="1:1")
    profiles.insert(0, "row_index", np.arange(1, len(profiles)+1))
    profiles["condition"] = profiles.arm.eq("case").astype(int)
    profiles["study"], profiles["species"] = "GSE111664", "mouse"
    profiles["full_library_size"], profiles["usable_library"] = sizes, sizes > 0
    features = pd.DataFrame({"row_index": np.arange(1,len(genes)+1), "feature_id":genes, "feature_name":genes,
                             "libraries_with_feature": [sum(g in gs for gs in feature_sets) for g in genes]})
    sparse.save_npz(output/"counts.npz", counts)
    for name, frame in (("features.tsv", features), ("profiles.tsv", profiles), ("donor_support.tsv", status),
                        ("cell_assignments.tsv.gz", assigned)):
        frame.to_csv(output/name, sep="\t", index=False)
    report = dict(series="GSE111664", output_shape=list(counts.shape), included_count_sum=int(sizes.sum()),
                  input_mass_by_library=totals, matrix_columns_across_libraries=raw_barcodes, author_cells=len(meta),
                  dispositions=statuses, technical_libraries=len(libs), biological_subjects=int(libs.subject_id.nunique()),
                  measurement="full-library raw count sums per retained mouse and cell type",
                  gene_axis="original mouse gene symbols", eligible_by_arm=status.groupby(
                      ["cell_type","arm"]).meets_min_cells.sum().unstack().to_dict())
    (output/"audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive","manifest","labels","output"):
        p.add_argument("--"+key, required=True, type=Path)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        work = Path(folder)/"data"
        work.mkdir()
        run(args,work)
        work.rename(args.output)


if __name__ == "__main__":
    main()
