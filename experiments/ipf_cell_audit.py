"""Audit GEO annotations and matrix-column support without opening expression counts.

Default inputs are the two discovery series. Barcode positions in the output
are one-based Matrix Market columns. Labels outside the registered crosswalk
are preserved in the audit but never assigned to a target by fuzzy matching.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory


FILES = {
    "GSE136831": ("AllCells.cellBarcodes.txt.gz", "AllCells.Samples.CellType.MetadataTable.txt.gz"),
    "GSE141259": ("WholeLung_barcodes.txt.gz", "WholeLung_cellinfo.csv.gz"),
    "GSE135893": ("barcodes.tsv.gz", "IPF_metadata.csv.gz"),
}
TARGETS = ("fibroblasts", "AT2", "macrophages", "vascular endothelial")
DEFAULT_LABELS = {
    "fibroblasts": ("Fibroblasts", "Fibroblast", "Alveolar fibroblasts", "Adventitial fibroblasts",
                    "Myofibroblasts"),
    "AT2": ("AT2", "ATII", "Alveolar type 2", "AT2 cells"),
    "macrophages": ("Macrophages", "Macrophage", "Alveolar macrophages", "Interstitial macrophages"),
    "vascular endothelial": ("Capillary endothelial cells", "Arterial endothelial cells",
                             "Venous endothelial cells", "Aerocytes", "General capillary"),
}


def library_aliases(series, row):
    title = row["title"]
    keys = {row["sample_id"], title}
    if row["subject_id"]:
        keys.add(row["subject_id"].removeprefix(series + ":"))
    if row.get("annotation_subject_alias"):
        keys.add(row["annotation_subject_alias"])
    if series == "GSE136831" and title.endswith(" scRNAseq"):
        keys.add(title.removesuffix(" scRNAseq"))
    elif series == "GSE141259":
        match = re.fullmatch(r"(\S+)\s+\[(muc\d+)\]", title)
        if match:
            keys.update(match.groups())
    elif series == "GSE135893":
        # The suffix on a VUILD code can identify a second sample from a donor.
        code = title.rsplit(",", 1)[-1].strip()
        if re.fullmatch(r"(?:VUILD|VUHD|TILD|THD)\d+(?:-\d+)?", code):
            keys.update((code, code.split("-")[0]))
    return keys


def manifest_lookup(series, path):
    aliases = defaultdict(list)
    eligible = {}
    samples = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["series"] != series:
                continue
            sample = row["sample_id"]
            if sample in samples:
                raise ValueError(f"{series}: duplicate manifest sample {sample}")
            samples.add(sample)
            if row["retention"] == "eligible":
                subject, arm = row["subject_id"], row["arm"]
                if not subject or arm not in {"case", "control"}:
                    raise ValueError(f"{series}: incomplete eligible manifest entry {sample}")
                if subject in eligible and eligible[subject] != arm:
                    raise ValueError(f"{series}: conflicting eligible arms for {subject}")
                eligible[subject] = arm
            for key in library_aliases(series, row):
                aliases[key].append(row)
    if not samples:
        raise ValueError(f"{series}: no manifest entries")
    linked = {}
    for alias, rows in aliases.items():
        dispositions = {(r["retention"], r["subject_id"], r["arm"]) for r in rows}
        if len(dispositions) != 1:
            linked[alias] = ("ambiguous_manifest_id", "", "", "")
        else:
            retention, subject, arm = dispositions.pop()
            # A repeated donor can identify a biological unit but not its precise
            # technical library. Preserve the full candidate GSM list.
            linked[alias] = (retention, subject, arm, "|".join(sorted(r["sample_id"] for r in rows)))
    return linked, eligible


def source_fields(series, fields):
    def first(options):
        for field in options:
            if field in fields:
                return field
        raise ValueError(f"{series}: none of {options} in metadata header {fields}")

    if series == "GSE136831":
        return first(["CellBarcode_Identity"]), first(["Subject_Identity"]), first(["Manuscript_Identity"])
    if series == "GSE141259":
        return first(["", "barcode"]), first(["orig.ident"]), first(["cell.type"])
    return (first(["", "barcode", "cell", "cell_id", "cell_barcode"]),
            first(["Sample_Name", "sample", "sample_id", "patient"]),
            first(["celltype", "cell_type", "CellType", "cluster"]))


def label_map(series, override):
    mapping = {s.casefold(): t for t, labels in DEFAULT_LABELS.items() for s in labels}
    for label, target in STUDY_LABELS.get(series, {}).items():
        mapping[label.casefold()] = target
    if override:
        with override.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row["series"] != series:
                    continue
                target = row["cell_type"]
                if target and target not in TARGETS:
                    raise ValueError(f"{series}: unrecognized target {target!r}")
                mapping[row["source_label"].casefold()] = target
    return mapping


STUDY_LABELS = {
    "GSE136831": {
        "Myofibroblast": "fibroblasts",
        "Macrophage_Alveolar": "macrophages",
        "VE_Arterial": "vascular endothelial",
        "VE_Capillary_A": "vascular endothelial",
        "VE_Capillary_B": "vascular endothelial",
        "VE_Peribronchial": "vascular endothelial",
        "VE_Venous": "vascular endothelial",
    },
    "GSE141259": {
        "Activated AT2 cells": "AT2",
        "AM (Bleo)": "macrophages",
        "AM (PBS)": "macrophages",
        "Cd163+/Cd11c- IMs": "macrophages",
        "Cd163-/Cd11c+ IMs": "macrophages",
        "Fn1+ macrophages": "macrophages",
        "M2 macrophages": "macrophages",
        "Recruited macrophages": "macrophages",
        "Resolution macrophages": "macrophages",
        "VECs": "vascular endothelial",
        "Vcam1+ VECs": "vascular endothelial",
        # Strunz et al., Figs. 1–2, distinguish the capillary and lymphatic
        # endothelial clusters. LECs stay out of the vascular target.
        "CECs": "vascular endothelial",
    },
    "GSE135893": {
        "HAS1 High Fibroblasts": "fibroblasts",
        "PLIN2+ Fibroblasts": "fibroblasts",
        "Proliferating Macrophages": "macrophages",
        # The author dictionary has a separate Lymphatic Endothelial Cells class.
        "Endothelial Cells": "vascular endothelial",
    },
}


def header_writer(handle, columns):
    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    return writer


def audit(series, args, work):
    aliases, donors = manifest_lookup(series, args.manifest)
    table = label_map(series, args.crosswalk)
    directory = args.root / series
    barcodes, annotations = [directory / f"{series}_{suffix}" for suffix in FILES[series]]
    label_counts = Counter()
    disposition = Counter()
    donor_counts = Counter()
    database = sqlite3.connect(work / "index.sqlite")
    try:
        database.execute("CREATE TABLE cells (col INTEGER PRIMARY KEY, barcode TEXT NOT NULL UNIQUE)")
        database.execute("CREATE TABLE annotations (barcode TEXT PRIMARY KEY, origin TEXT NOT NULL, "
                         "label TEXT NOT NULL, coarse TEXT NOT NULL, status TEXT NOT NULL, "
                         "donor TEXT NOT NULL, arm TEXT NOT NULL, gsm TEXT NOT NULL)")
        with gzip.open(barcodes, "rt", newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle, delimiter="\t")
            for col, record in enumerate(reader, 1):
                if len(record) != 1 or not record[0]:
                    raise ValueError(f"{series}: invalid barcode record at position {col}")
                try:
                    database.execute("INSERT INTO cells VALUES (?,?)", (col, record[0]))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"{series}: duplicate matrix barcode {record[0]!r}") from exc
        sep = "\t" if series == "GSE136831" else ","
        with gzip.open(annotations, "rt", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, delimiter=sep)
            barcode_field, origin_field, label_field = source_fields(series, reader.fieldnames or [])
            for number, row in enumerate(reader, start=2):
                barcode = row[barcode_field]
                origin = row[origin_field]
                label = row[label_field]
                if not barcode or origin is None or label is None or None in row:
                    raise ValueError(f"{series}: malformed annotation at line {number}")
                coarse = table.get(label.casefold(), "")
                status, donor, arm, gsm = aliases.get(origin, ("unmatched_manifest_id", "", "", ""))
                if status == "eligible":
                    status = "retained" if coarse else "outside_target_or_unresolved_label"
                try:
                    database.execute("INSERT INTO annotations VALUES (?,?,?,?,?,?,?,?)",
                                     (barcode, origin, label, coarse, status, donor, arm, gsm))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"{series}: duplicate annotated barcode {barcode!r}") from exc
        database.commit()
        database.row_factory = sqlite3.Row
        count = lambda stmt: database.execute(stmt).fetchone()[0]
        n_annotation = count("SELECT COUNT(*) FROM annotations")
        n_matrix = count("SELECT COUNT(*) FROM cells")
        n_joined = count("SELECT COUNT(*) FROM cells JOIN annotations USING (barcode)")
        if not n_joined:
            raise ValueError(f"{series}: no exact matrix barcode links across {n_matrix} matrix columns "
                             f"and {n_annotation} annotation rows")
        with gzip.open(work / "cell_assignments.tsv.gz", "wt", newline="") as handle:
            writer = header_writer(handle, ("series", "column_index", "barcode", "source_sample",
                                           "source_label", "cell_type", "subject_id", "arm", "manifest_samples"))
            cursor = database.execute("SELECT c.col, a.* FROM cells c JOIN annotations a USING (barcode) "
                                      "ORDER BY c.col")
            for row in cursor:
                label_counts[row["label"], row["coarse"], row["status"]] += 1
                disposition[row["status"]] += 1
                if row["status"] != "retained":
                    continue
                donor_counts[row["donor"], row["coarse"]] += 1
                writer.writerow((series, row["col"], row["barcode"], row["origin"], row["label"],
                                 row["coarse"], row["donor"], row["arm"], row["gsm"]))
        with (work / "donor_support.tsv").open("w", newline="") as handle:
            writer = header_writer(handle, ("series", "subject_id", "arm", "cell_type", "cells", "meets_min_cells"))
            for donor, arm in sorted(donors.items()):
                for target in TARGETS:
                    n = donor_counts[donor, target]
                    writer.writerow((series, donor, arm, target, n, int(n >= args.min_cells)))
        with (work / "source_labels.tsv").open("w", newline="") as handle:
            writer = header_writer(handle, ("series", "source_label", "cell_type", "disposition", "matrix_cells"))
            for (label, target, status), n in sorted(label_counts.items()):
                writer.writerow((series, label, target, status, n))
        with (work / "source_ids.tsv").open("w", newline="") as handle:
            writer = header_writer(handle, ("series", "source_sample", "manifest_status", "subject_id",
                                           "arm", "manifest_samples", "annotation_rows"))
            for origin, n in database.execute("SELECT origin, count(*) FROM annotations GROUP BY origin ORDER BY origin"):
                joined = aliases.get(origin, ("unmatched_manifest_id", "", "", ""))
                writer.writerow((series, origin, *joined, n))
    finally:
        database.close()
    report = {"series": series, "matrix_columns": n_matrix, "annotation_rows": n_annotation,
              "exact_barcode_matches": n_joined, "matrix_without_annotations": n_matrix - n_joined,
              "annotations_without_matrix": n_annotation - n_joined,
              "metadata_columns": {"barcode": barcode_field, "source_sample": origin_field, "label": label_field},
              "joined_cell_dispositions": dict(disposition), "eligible_subjects": len(donors),
              "min_cells_per_subject_and_type": args.min_cells,
              "subjects_meeting_minimum": {
                  target: {arm: sum(donor_counts[subject, target] >= args.min_cells
                                    for subject, group in donors.items() if group == arm)
                           for arm in ("control", "case")}
                  for target in TARGETS
              },
              "unit": "published matrix cell barcode",
              "stage": "annotation support before count-based QC or aliquot splitting"}
    (work / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="ipf_intake.py cache directory")
    parser.add_argument("--manifest", required=True, type=Path, help="Library-level audit TSV with eligibility flags")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--series", choices=sorted(FILES), nargs="+", default=["GSE136831", "GSE141259"])
    parser.add_argument("--min-cells", type=int, default=20,
                        help="Primary support threshold per donor and cell type (default 20). "
                             "Use 24 for a separate reporter aliquot support audit.")
    parser.add_argument("--crosswalk", type=Path, help="Optional exact label mappings TSV (series, source_label, cell_type)")
    args = parser.parse_args()
    if args.min_cells < 1:
        parser.error("--min-cells must be positive")
    for series in dict.fromkeys(args.series):
        dest = args.output / series
        dest.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest) as folder:
            work = Path(folder)
            audit(series, args, work)
            for name in ("source_ids.tsv", "source_labels.tsv", "donor_support.tsv", "cell_assignments.tsv.gz", "audit.json"):
                (work / name).replace(dest / name)
        print(f"{series}: {dest / 'audit.json'}", flush=True)


if __name__ == "__main__":
    main()
