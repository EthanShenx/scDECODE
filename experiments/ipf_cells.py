"""Build lossless sparse per-cell caches on the server. No effects are estimated here."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse

from experiments.ipf_pseudobulk import FILES, _matrix_header, _read_features

TRUCHI = {"GSE234197_young": "GSM7454030_YoungD14", "GSE234197_aged": "GSM7454032_OldD14"}


def source_paths(root, series):
    if series in FILES:
        species, matrix, features, barcodes = FILES[series]
        return species, tuple(root / "intake" / series / (series + "_" + part) for part in (matrix, features, barcodes))
    prefix = TRUCHI[series]
    return "mouse", tuple(root / "intake/GSE234197/day14-audit" / (prefix + "_" + part) for part in
                          ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz"))


def convert(root, series):
    dest = root / "analysis/cells" / series
    species, (matrix, features, barcodes) = source_paths(root, series)
    assignments = root / "qc/cells" / series / "cell_assignments.tsv.gz"
    names = [matrix, features, barcodes, assignments]
    provenance = {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in names}
    if (dest / "receipt.json").exists():
        old = json.loads((dest / "receipt.json").read_text())
        if old["inputs"] != provenance:
            raise ValueError(f"{series} sources changed after conversion")
        return
    meta = pd.read_csv(assignments, sep="\t", dtype={"subject_id": str})
    meta = meta.sort_values("column_index").reset_index(drop=True)
    cols = meta.column_index.to_numpy(np.int64) - 1
    if len(np.unique(cols)) != len(cols) or meta.barcode.duplicated().any() or not meta.arm.isin(["case", "control"]).all():
        raise ValueError("Invalid assignment keys or condition")
    original = pd.read_csv(barcodes, header=None, sep="\t", dtype=str)[0].to_numpy()
    if not np.array_equal(original[cols], meta.barcode) or (cols < 0).any():
        raise ValueError(f"{series} source barcode mismatch")
    meta = meta.rename(columns={"subject_id": "donor_id"}).assign(study=series, species=species,
        condition=meta.arm.eq("case").astype(int), state=meta.cell_type)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temporary, gzip.open(matrix, "rb") as stream:
        work = Path(temporary) / "counts"
        work.mkdir()
        digest = hashlib.sha256()
        ng, nc, declared = _matrix_header(stream, digest)
        if nc != len(original):
            raise ValueError("Barcode file size differs from source columns")
        feature_table = _read_features(features, ng)
        lookup = np.full(nc, -1, dtype=np.int32)
        lookup[cols] = np.arange(len(cols))
        # Write one triplet stream on disk and fill sparse CSR by row after counting entries.
        # The source need not sort coordinates. Integer duplicate coordinates are summed.
        row_counts = np.zeros(len(cols), dtype=np.int64)
        depth = np.zeros(len(cols), dtype=np.int64)
        pieces = []
        seen = 0
        total = 0
        old_percent = -1
        with (work / "triplets.bin").open("wb") as tmp:
            while True:
                raw = stream.read(16 << 20)
                if not raw:
                    break
                raw += stream.readline()
                from io import BytesIO
                frame = pd.read_csv(BytesIO(raw), sep=r"\s+", header=None)
                gene, cell, values = (frame[i].to_numpy() for i in range(3))
                if gene.min() < 1 or gene.max() > ng or cell.min() < 1 or cell.max() > nc:
                    raise ValueError("Out-of-range count coordinate")
                keep = lookup[cell - 1] >= 0
                row, col, val = lookup[cell[keep] - 1], gene[keep] - 1, values[keep]
                if not np.isfinite(val).all() or (val < 0).any() or (val > np.iinfo(np.int32).max).any() or (val != np.floor(val)).any():
                    raise ValueError("Invalid count")
                seen += len(values)
                total += len(val)
                row_counts += np.bincount(row, minlength=len(cols))
                np.add.at(depth, row, val.astype(np.int64))
                np.column_stack((row, col, val)).astype(np.int32).tofile(tmp)
                pieces.append(len(val))
                percent = 10 * seen // max(declared, 1)
                if percent > old_percent:
                    print(series, seen, "/", declared, flush=True)
                    old_percent = percent
        if seen != declared or not total:
            raise ValueError("Incomplete source")
        ptr = np.r_[0, np.cumsum(row_counts)]
        cursor = ptr[:-1].copy()
        indices = np.empty(total, dtype=np.int32)
        counts = np.empty(total, dtype=np.int32)
        with (work / "triplets.bin").open("rb") as saved:
            for n in pieces:
                if not n:
                    continue
                chunk = np.fromfile(saved, dtype=np.int32, count=3*n).reshape(n, 3)
                order = np.argsort(chunk[:, 0], kind="stable")
                row = chunk[order, 0]
                keys, starts, lengths = np.unique(row, return_index=True, return_counts=True)
                positions = np.repeat(cursor[keys] - starts, lengths) + np.arange(n)
                indices[positions], counts[positions] = chunk[order, 1], chunk[order, 2]
                cursor[keys] += lengths
        (work / "triplets.bin").unlink()
        data = sparse.csr_matrix((counts, indices, ptr), shape=(len(cols), ng))
        data.sum_duplicates()
        if not np.array_equal(np.asarray(data.sum(axis=1, dtype=np.int64)).ravel(), depth):
            raise ValueError("Single-cell full-library totals differ from source")
        sparse.save_npz(work / "counts.npz", data, compressed=False)
        meta.assign(full_library_size=depth).to_csv(work / "obs.tsv.gz", sep="\t", index=False)
        feature_table.to_csv(work / "features.tsv", sep="\t", index=False)
        receipt = {"inputs": provenance, "cells": len(cols), "features": ng, "retained_count_mass": int(depth.sum()),
                   "source_entries_checked": seen, "included_entries": total}
        (work / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        os.rename(work, dest)
        print(series, receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("series", choices=[*FILES, *TRUCHI])
    args = parser.parse_args()
    convert(args.root, args.series)
