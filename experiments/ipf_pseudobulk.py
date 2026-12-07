"""Sum audited cells in a staged GEO genes-by-cells Matrix Market file.

python -m experiments.ipf_pseudobulk --root GEO_CACHE --audit CELL_AUDIT \
    --output DERIVED_ROOT --series GSE136831 GSE141259

The audit's column_index is one-based. Counts are accumulated across technical
libraries by subject and matched cell type. Output counts.npz is a scipy CSR
matrix (profile rows by original feature columns). profiles.tsv and features.tsv
record one-based output positions. Full library sizes include every input gene.
The 20-cell flag describes primary eligibility; counts for sparse groups are
retained with their observed support. No group effect is estimated here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse


FILES = {
    "GSE136831": ("human", "RawCounts_Sparse.mtx.gz", "AllCells.GeneIDs.txt.gz", "AllCells.cellBarcodes.txt.gz"),
    "GSE141259": ("mouse", "WholeLung_rawcounts.mtx.gz", "WholeLung_genes.txt.gz", "WholeLung_barcodes.txt.gz"),
    "GSE135893": ("human", "matrix.mtx.gz", "genes.tsv.gz", "barcodes.tsv.gz"),
}
INT_MAX = int(np.iinfo(np.int64).max)


def _matrix_header(stream, digest):
    header = stream.readline()
    digest.update(header)
    words = header.lower().split()
    if (len(words) != 5 or words[:3] != [b"%%matrixmarket", b"matrix", b"coordinate"]
            or words[3] not in (b"integer", b"real") or words[4] != b"general"):
        raise ValueError(f"Expected a general integer/real coordinate Matrix Market header, found {header!r}")
    for line in stream:
        digest.update(line)
        if line.lstrip().startswith(b"%") or not line.strip():
            continue
        tokens = line.split()
        if len(tokens) != 3 or not all(token.isdigit() for token in tokens):
            raise ValueError("Malformed matrix dimension record.")
        n_genes, n_cells, entries = map(int, tokens)
        if min(n_genes, n_cells) < 1 or max(n_genes, n_cells, entries) > INT_MAX:
            raise ValueError("Invalid matrix dimensions.")
        return n_genes, n_cells, entries
    raise ValueError("Missing matrix dimensions.")


def _read_features(path, count):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    if len(rows) == count+1 and rows[0] and rows[0][0].casefold() in {
        "gene", "gene_id", "geneid", "geneids", "gene_ids", "feature_id", "id", "ensembl_geneid",
    }:
        rows = rows[1:]
    if len(rows) != count or any(not row or not row[0] for row in rows):
        raise ValueError(f"{path.name}: expected {count} nonempty original feature identifiers.")
    width = max(map(len, rows))
    columns = ["feature_id", "feature_name", "feature_type"][:width]
    columns.extend(f"original_field_{i}" for i in range(4, width+1))
    features = pd.DataFrame(rows, columns=columns).fillna("")
    features.insert(0, "row_index", np.arange(1, count+1))
    return features


def _assignment_index(series, path, barcodes, n_cells):
    lookup = np.full(n_cells, -1, dtype=np.int32)
    profiles, profile_ids, expected_barcodes, assigned_names = [], {}, {}, set()
    tallies = Counter()
    donor_arms = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            col = int(row["column_index"])-1
            barcode = row["barcode"]
            donor, arm, cell_type = row["subject_id"], row["arm"], row["cell_type"]
            if row["series"] != series or not donor or not cell_type or arm not in {"case", "control"}:
                raise ValueError(f"{series}: invalid retained assignment at matrix column {col+1}.")
            if not 0 <= col < n_cells or lookup[col] != -1 or not barcode or barcode in assigned_names:
                raise ValueError(f"{series}: duplicate, blank or invalid assignment at matrix column {col+1}.")
            if donor_arms.setdefault(donor, arm) != arm:
                raise ValueError(f"{series}: conflicting arms for donor {donor}.")
            key = donor, arm, cell_type
            if key not in profile_ids:
                profile_ids[key] = len(profiles)
                profiles.append(key)
            lookup[col] = profile_ids[key]
            expected_barcodes[col] = barcode
            assigned_names.add(barcode)
            tallies[key] += 1
    if not profiles:
        raise ValueError(f"{series}: no audited donor/cell-type assignments.")
    total = 0
    with gzip.open(barcodes, "rt", newline="", encoding="utf-8-sig") as handle:
        for total, row in enumerate(csv.reader(handle, delimiter="\t"), 1):
            if len(row) != 1 or not row[0]:
                raise ValueError(f"{series}: malformed barcode at column {total}.")
            barcode = expected_barcodes.get(total-1)
            if barcode is not None and row[0] != barcode:
                raise ValueError(f"{series}: assignment disagrees with original barcode at column {total}.")
    if total != n_cells:
        raise ValueError(f"{series}: barcode file has {total} columns, matrix has {n_cells}.")
    subjects = pd.DataFrame(profiles, columns=["donor_id", "arm", "cell_type"])
    subjects["condition"] = subjects.arm.eq("case").astype(int)
    subjects["cells"] = [tallies[key] for key in profiles]
    return lookup, subjects


def _integer_column(series, raw, i):
    if series.dtype.kind in "iu":
        if series.min() < 0 or int(series.max()) > INT_MAX:
            raise ValueError("Negative or out-of-range count or coordinate.")
        return series.to_numpy(dtype=np.int64, copy=False)
    if i < 2:
        raise ValueError("Gene and barcode coordinates must be integer indices.")
    # Matrix Market 'real' exports can legitimately contain counts like 3.0 or
    # 2E2. Read the original tokens so double rounding cannot turn a fraction
    # or an overflowing integer into a valid count.
    exact = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None, usecols=[i], dtype=str,
                        keep_default_na=False).iloc[:, 0]
    converted = {}
    for token in exact.unique():
        try:
            value = Decimal(token)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Invalid count {token!r}.") from exc
        if not value.is_finite() or not 0 <= value <= INT_MAX or value != value.to_integral_value():
            raise ValueError(f"Non-integer or out-of-range count {token!r}.")
        converted[token] = int(value)
    return exact.map(converted).to_numpy(dtype=np.int64)


def _total(counts):
    if len(counts) == 0:
        return 0
    if int(counts.max()) * len(counts) <= INT_MAX:
        return int(counts.sum(dtype=np.int64))
    return sum(map(int, counts))


def aggregate(source, assignments, barcode_path, features_path, cell_audit, output, series, min_cells, block_bytes):
    digest = hashlib.sha256()
    with gzip.open(source, "rb") as matrix:
        ng, nc, declared = _matrix_header(matrix, digest)
        audited = json.loads(cell_audit.read_text())
        if audited.get("series") != series or audited.get("matrix_columns") != nc:
            raise ValueError("Audited barcode universe disagrees with matrix header.")
        features = _read_features(features_path, ng)
        group_for_cell, profiles = _assignment_index(series, assignments, barcode_path, nc)
        if int(profiles.cells.sum()) != audited["joined_cell_dispositions"].get("retained", 0):
            raise ValueError("Audited and observed retained-cell counts differ.")
        n_profiles = len(profiles)
        # This scratch array grows with the output, independent of input nnz.
        with TemporaryDirectory(dir=output) as scratch:
            dense = np.memmap(Path(scratch)/"sums.int64", mode="w+", dtype=np.int64, shape=(n_profiles, ng))
            profile_totals = np.zeros(n_profiles, dtype=np.int64)
            grand_total = retained = kept_entries = seen = 0
            last_percent = -10
            while lines := matrix.readlines(block_bytes):
                raw = b"".join(lines)
                del lines
                digest.update(raw)
                if b"%" in raw:
                    raw = b"".join(line for line in raw.splitlines(keepends=True)
                                   if not line.lstrip().startswith(b"%"))
                if not raw.strip():
                    continue
                frame = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None, keep_default_na=False)
                if frame.shape[1] != 3:
                    raise ValueError("Matrix entries must have exactly three fields.")
                gene, cell, counts = (_integer_column(frame[i], raw, i) for i in range(3))
                if gene.min() < 1 or gene.max() > ng or cell.min() < 1 or cell.max() > nc:
                    raise ValueError("Matrix coordinate outside declared dimensions.")
                seen += len(counts)
                if seen > declared:
                    raise ValueError("More coordinate records than declared in the header.")
                grand_total += _total(counts)
                which = group_for_cell[cell-1]
                keep = which >= 0
                selected_counts = counts[keep]
                retained += _total(selected_counts)
                if retained > INT_MAX:
                    raise OverflowError("Retained count mass exceeds int64 capacity.")
                # Integer scatter-add preserves duplicates and never accumulates in floating point.
                group_indices = which[keep]
                np.add.at(dense, (group_indices, gene[keep]-1), selected_counts)
                np.add.at(profile_totals, group_indices, selected_counts)
                kept_entries += int(keep.sum())
                percent = 100 * seen // max(1, declared)
                if percent >= last_percent+10:
                    print(f"{series}: {seen:,}/{declared:,} entries ({percent}%)", flush=True)
                    last_percent = percent
            if seen != declared:
                raise ValueError(f"Read {seen} coordinate records; header declares {declared}.")
            counts_by_profile = sparse.csr_matrix(dense)
            del dense
        sums = np.asarray(counts_by_profile.sum(axis=1)).ravel()
        if not np.array_equal(sums, profile_totals) or _total(sums) != retained or retained > grand_total:
            raise ValueError("Pseudobulk input/output mass mismatch.")
    profiles.insert(0, "row_index", np.arange(1, n_profiles+1))
    profiles["study"] = series
    profiles["species"] = FILES[series][0]
    profiles["full_library_size"] = profile_totals
    profiles["meets_min_cells"] = profiles.cells >= min_cells
    profiles["usable_library"] = profiles.full_library_size > 0
    sparse.save_npz(output/"counts.npz", counts_by_profile)
    profiles.to_csv(output/"profiles.tsv", sep="\t", index=False)
    features.to_csv(output/"features.tsv", sep="\t", index=False)
    return {
        "series": series, "orientation": "profiles_by_original_features", "source_matrix_dimensions": [ng, nc],
        "matrix_market_entries": seen, "retained_entries": kept_entries, "retained_cells": int(profiles.cells.sum()),
        "original_count_sum": grand_total, "excluded_count_sum": grand_total-retained,
        "included_count_sum": retained, "output_count_sum": _total(sums), "output_profile_totals_verified": True,
        "matrix_sha256_uncompressed": digest.hexdigest(), "output_shape": list(counts_by_profile.shape),
        "duplicate_feature_ids_rows": int(features.feature_id.duplicated(keep=False).sum()), "min_cells": min_cells,
    }


def _file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(root, audit_root, out_root, series, min_cells, block_bytes):
    _, matrix, features, barcodes = FILES[series]
    cache = root/series
    audit = audit_root/series
    sources = [cache/f"{series}_{matrix}", audit/"cell_assignments.tsv.gz", cache/f"{series}_{barcodes}",
               cache/f"{series}_{features}", audit/"audit.json"]
    provenance = {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in sources}
    dest = out_root/series
    outputs = ("counts.npz", "features.tsv", "profiles.tsv")
    if dest.exists():
        previous = json.loads((dest/"audit.json").read_text())
        if (previous.get("inputs_size_mtime_ns") == provenance and previous.get("min_cells") == min_cells
                and all((dest/k).is_file() and _file_hash(dest/k) == previous.get("output_sha256", {}).get(k)
                        for k in outputs)):
            print(f"{series}: existing verified summary {dest}", flush=True)
            return
        raise FileExistsError(f"Existing output differs from this run: {dest}. Supply a new output root.")
    out_root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out_root) as temp:
        work = Path(temp)/series
        work.mkdir()
        report = aggregate(*sources, work, series, min_cells, block_bytes)
        report["inputs_size_mtime_ns"] = provenance
        report["output_sha256"] = {k: _file_hash(work/k) for k in outputs}
        (work/"audit.json").write_text(json.dumps(report, indent=2)+"\n")
        os.rename(work, dest)
    print(f"{series}: {dest}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--audit", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--series", choices=tuple(FILES), nargs="+", default=["GSE136831", "GSE141259"])
    p.add_argument("--block-mib", type=int, default=8)
    p.add_argument("--min-cells", type=int, default=20)
    args = p.parse_args()
    if min(args.min_cells, args.block_mib) < 1:
        p.error("--min-cells and --block-mib must be positive")
    for series in dict.fromkeys(args.series):
        run(args.root, args.audit, args.output, series, args.min_cells, args.block_mib*1024**2)


if __name__ == "__main__":
    main()
