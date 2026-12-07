"""Join Truchi's published day-14 cell/animal assignments to original RNA columns.

Inputs are the ipf_truchi_metadata.R export, the raw ipf_truchi.py tag audit,
and the deposited HTO workbook. The author object contains QC-retained assigned
cells; it does not label discarded barcodes as doublets or negatives. Raw HTO
is retained as an independent crosscheck. Other ages and time points are
excluded from the young primary group by sample-qualified barcode identity.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from experiments.ipf_truchi import LIBRARIES, barcode_key, tag_map

MAP = {"Fibroblasts": "fibroblasts", "AT2": "AT2", **dict.fromkeys(
    ("AM1", "AM2", "AM3", "IM", "Prolif. AM"), "macrophages"),
    **dict.fromkeys(("Arterial EC", "Venous EC", "aCap", "gCap"), "vascular endothelial")}
AGE = {"Young D14": "young", "Old D14": "aged"}


def read_author(metadata, targets):
    joined = {}
    with gzip.open(metadata, "rt", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            age = AGE.get(row["orig.ident"])
            if age is None:
                continue
            sample = row["orig.ident"].replace(" ", "_")
            prefix = sample+"."
            barcode = row["barcode"].removeprefix(prefix)
            if row["seurat_cell_id"] != row["barcode"] or not re.fullmatch(r"[ACGT]+", barcode):
                raise ValueError("Author cell barcode disagrees with indexed cell identity or pool.")
            match = re.fullmatch(re.escape(prefix) + r"(A030[1-6])_(PBS|Bleo)", row["mice"])
            if not match:
                raise ValueError(f"Unrecognized author animal {row['mice']!r}")
            tag, treatment = match.groups()
            arm = targets[tag][1]
            if (treatment == "PBS") != (arm == "control") or (row["condition"] == "PBS") != (arm == "control"):
                raise ValueError(f"Treatment call disagrees with workbook for {row['mice']}.")
            if (age, barcode) in joined or not row["celltype"]:
                raise ValueError("Nonunique or unannotated author cell.")
            joined[age, barcode] = (tag, arm, row["celltype"])
    return joined


def write_tsv(path, columns, data):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "raw-tags", "tag-map", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    targets = tag_map(args.tag_map)
    author = read_author(args.metadata, targets)
    with gzip.open(args.raw_tags, "rt", newline="") as stream:
        raw = list(csv.DictReader(stream, delimiter="\t"))
    identifiers = {(r["age_group"], barcode_key(r["barcode"])) for r in raw}
    if len(raw) != len(identifiers) or set(author)-identifiers:
        raise ValueError("Published cells must map uniquely and completely into age-qualified raw RNA barcodes.")
    for age, (gsm, hto, scope) in LIBRARIES.items():
        series = "GSE234197_"+age
        selected = [r for r in raw if r["age_group"] == age]
        if not selected or any(int(r["column_index"]) != j or r["rna_gsm"] != gsm
                               for j, r in enumerate(selected, 1)):
            raise ValueError("Unexpected RNA columns or pool identity in tag audit.")
        rows, labels, support, concord = [], Counter(), Counter(), Counter()
        tag_matrix = Counter()
        for r in selected:
            who = author.get((age, barcode_key(r["barcode"])))
            if who is None:
                continue
            tag, arm, orig = who
            cell = MAP.get(orig, "")
            labels[orig, cell] += 1
            if r["raw_call"] == "singlet":
                same = tag == r["raw_singlet_tag"]
                concord["agree" if same else "disagree"] += 1
                tag_matrix[tag, r["raw_singlet_tag"]] += 1
                comparison = "agree" if same else "disagree"
            else:
                concord["inconclusive_raw_call"] += 1
                comparison = "inconclusive_raw_call"
            if cell:
                support[tag, cell] += 1
                rows.append((series, r["column_index"], r["barcode"], gsm, orig, cell, f"GSE234197:{gsm}:{tag}",
                             arm, gsm, tag, r["raw_call"], r["raw_singlet_tag"], comparison))
        donors = [(series, f"GSE234197:{gsm}:{tag}", arm, cell, support[tag, cell], int(support[tag, cell] >= 20))
                  for tag, (_, arm) in sorted(targets.items()) for cell in sorted(set(MAP.values()))]
        dest = args.output/series
        dest.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest) as temp:
            work = Path(temp)
            write_tsv(work/"cell_assignments.tsv.gz", ["series", "column_index", "barcode", "source_sample", "source_label",
                      "cell_type", "subject_id", "arm", "manifest_samples", "author_tag", "raw_call", "raw_tag",
                      "tag_crosscheck"], rows)
            write_tsv(work/"donor_support.tsv", ["series", "subject_id", "arm", "cell_type", "cells", "meets_min_cells"], donors)
            write_tsv(work/"source_labels.tsv", ["source_label", "cell_type", "published_cells"],
                      [(orig, cell, count) for (orig, cell), count in sorted(labels.items())])
            write_tsv(work/"hto_crosscheck.tsv", ["author_tag", "raw_tag", "cells"],
                      [(a,b,n) for (a,b),n in sorted(tag_matrix.items())])
            report = dict(series=series, geo_series="GSE234197", scope=scope, rna_library=gsm, hto_library=hto,
                          matrix_columns=len(selected), eligible_subjects=len(targets), published_assigned_cells=sum(labels.values()),
                          exact_barcode_matches=sum(labels.values()), source_annotations="published Seurat celltype and mice",
                          raw_hto_crosscheck=dict(concord), min_cells_per_subject_and_type=20,
                          joined_cell_dispositions={"retained": len(rows), "outside_target_or_unresolved_label":sum(labels.values())-len(rows)},
                          author_metadata_sha256=hashlib.sha256(args.metadata.read_bytes()).hexdigest())
            (work/"audit.json").write_text(json.dumps(report, indent=2)+"\n")
            for file in sorted(work.iterdir(), key=lambda x: x.name == "audit.json"):
                file.replace(dest/file.name)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
