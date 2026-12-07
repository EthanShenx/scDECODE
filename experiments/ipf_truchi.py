"""Audit tag-to-mouse support in the two GSE234197 day-14 RNA libraries.

Reads the original GEO tar and two-column HTO assignment workbook in place.
The RNA audit checks matrix dimensions and barcode identity. It never reads
gene expression values. Optional author calls (TSV, optionally gzipped) use
age_group, barcode, classification, tag and optionally cell_type. Barcodes are
the original RNA barcode within the respective day-14 pool.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import gzip
import io
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile


LIBRARIES = {
    "young": ("GSM7454030", "GSM7454031", "primary"),
    "aged": ("GSM7454032", "GSM7454033", "age sensitivity"),
}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def tag_map(path):
    with ZipFile(path) as book:
        sheets = [k for k in book.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", k)]
        if len(sheets) != 1:
            raise ValueError(f"Expected one deposited tag map worksheet, found {sheets}")
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            shared = ET.fromstring(book.read("xl/sharedStrings.xml"))
            strings = ["".join(n.text or "" for n in item.iter(NS + "t")) for item in shared]
        targets = {}
        for row in ET.fromstring(book.read(sheets[0])).iter(NS + "row"):
            cells = {}
            for cell in row.findall(NS + "c"):
                col = re.sub(r"\d+", "", cell.attrib["r"])
                value = (cell.findtext(NS + "v") or "").strip()
                if cell.get("t") == "s":
                    value = strings[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = "".join(n.text or "" for n in cell.iter(NS + "t"))
                cells[col] = value.strip()
            if not cells.get("A") and not cells.get("B"):
                continue
            match = re.fullmatch(r"(A03\d{2})-([ACGT]+)", cells.get("A", ""), re.I)
            treatment = cells.get("B", "").casefold()
            if not match or treatment not in {"pbs", "bleomycin"}:
                raise ValueError(f"Unexpected tag workbook row {cells}")
            tag, sequence = (v.upper() for v in match.groups())
            if tag in targets or any(r[0] == sequence for r in targets.values()):
                raise ValueError(f"Nonunique workbook tag or sequence for {tag}")
            targets[tag] = (sequence, "case" if treatment == "bleomycin" else "control")
    if set(targets) != {f"A030{i}" for i in range(1, 7)}:
        raise ValueError("Workbook does not contain the registered six tags")
    if Counter(arm for _, arm in targets.values()) != {"case": 3, "control": 3}:
        raise ValueError("Workbook disagrees with the registered 3 + 3 tag design")
    return targets


@contextmanager
def member_text(archive, member):
    with archive.extractfile(member) as raw, gzip.GzipFile(fileobj=raw) as payload:
        with io.TextIOWrapper(payload, encoding="utf-8-sig", newline="") as handle:
            yield handle


def match_member(archive, gsm, suffixes):
    matches = [m for m in archive.getmembers() if m.isfile()
               and Path(m.name).name.startswith(gsm + "_")
               and Path(m.name).name.lower().endswith(suffixes)]
    if len(matches) != 1:
        inventory = [m.name for m in archive.getmembers() if Path(m.name).name.startswith(gsm + "_")]
        raise ValueError(f"{gsm}: expected one {suffixes} member, found inventory {inventory}")
    return matches[0]


def table(archive, member):
    with member_text(archive, member) as handle:
        return list(csv.reader(handle, delimiter="\t"))


def barcode_key(value):
    # CITE-seq-Count can omit the 10x GEM group suffix on the RNA barcode.
    return value.removesuffix("-1")


def unique_barcodes(rows, member):
    if any(len(r) != 1 or not r[0] for r in rows):
        raise ValueError(f"{member.name}: missing or multicolumn barcode")
    barcodes = [r[0] for r in rows]
    if len({barcode_key(b) for b in barcodes}) != len(barcodes):
        raise ValueError(f"{member.name}: duplicate barcode after normalizing optional -1")
    return barcodes


def matrix_header(handle):
    header = handle.readline().strip().lower().split()
    if header not in (["%%matrixmarket", "matrix", "coordinate", "integer", "general"],
                      ["%%matrixmarket", "matrix", "coordinate", "real", "general"]):
        raise ValueError(f"Unexpected Matrix Market header {header}")
    dimensions = next(line for line in handle if line.strip() and not line.startswith("%")).split()
    if len(dimensions) != 3 or not all(v.isdigit() for v in dimensions):
        raise ValueError(f"Invalid matrix dimensions {dimensions}")
    return tuple(map(int, dimensions))


def identify_tag(fields, targets):
    text = " ".join(fields).upper()
    hits = {tag for tag, (seq, _) in targets.items()
            if re.search(rf"(?<![A-Z0-9]){tag}(?![A-Z0-9])", text) or seq in text}
    if len(hits) == 1:
        return hits.pop()
    if not hits and any(value.casefold() in {"unmapped", "unassigned", "unmapped_reads"}
                        for value in fields):
        return ""
    raise ValueError(f"Cannot tie feature {fields} to a unique workbook tag")


def read_author(path, targets):
    if path is None:
        return {}
    opener = gzip.open if path.suffix == ".gz" else open
    records = {}
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"age_group", "barcode", "classification", "tag"} <= set(reader.fieldnames or ()):
            raise ValueError("Author export requires age_group, barcode, classification and tag")
        for row in reader:
            age = row["age_group"].strip().lower()
            age = "aged" if age == "old" else age
            barcode = barcode_key(row["barcode"].strip())
            classification = row["classification"].strip().lower()
            if age not in LIBRARIES or not barcode or classification not in {"singlet", "doublet", "negative"}:
                raise ValueError(f"Invalid author assignment for {age}/{barcode}: {classification}")
            tag = identify_tag([row["tag"]], targets) if classification == "singlet" else ""
            if (age, barcode) in records or (classification == "singlet" and not tag):
                raise ValueError(f"Duplicate or missing author singlet tag for {age}/{barcode}")
            records[age, barcode] = (classification, tag, row.get("cell_type") or "")
    return records


def read_hto(archive, gsm, targets):
    bc = match_member(archive, gsm, ("barcodes.tsv.gz", "barcodes.txt.gz"))
    ft = match_member(archive, gsm, ("features.tsv.gz", "genes.tsv.gz", "features.txt.gz"))
    mx = match_member(archive, gsm, (".mtx.gz",))
    barcodes = unique_barcodes(table(archive, bc), bc)
    features = [identify_tag(r, targets) for r in table(archive, ft)]
    if sorted(f for f in features if f) != sorted(targets):
        raise ValueError(f"{gsm}: hash feature identities disagree with tag workbook")
    barcode_counts = {}
    with member_text(archive, mx) as stream:
        nr, nc, nnz = matrix_header(stream)
        if (nr, nc) != (len(features), len(barcodes)):
            raise ValueError(f"{gsm}: HTO matrix dimensions disagree with its feature/barcode files")
        seen = 0
        for line in stream:
            if not line.strip() or line.startswith("%"):
                continue
            data = line.split()
            if (len(data) != 3 or not data[0].isdigit() or not data[1].isdigit()
                    or not re.fullmatch(r"\d+(?:\.0+)?", data[2])):
                raise ValueError(f"{gsm}: HTO matrix must contain nonnegative integer counts")
            i, j = int(data[0]), int(data[1])
            count = int(data[2].partition(".")[0])
            if not 1 <= i <= nr or not 1 <= j <= nc:
                raise ValueError(f"{gsm}: HTO coordinate outside declared dimensions")
            seen += 1
            tag = features[i-1]
            if tag and count:
                barcode = barcode_key(barcodes[j-1])
                barcode_counts.setdefault(barcode, Counter())[tag] += count
        if nnz != seen:
            raise ValueError(f"{gsm}: expected {nnz} HTO records, read {seen}")
    return {barcode_key(b) for b in barcodes}, barcode_counts, [m.name for m in (bc, ft, mx)]


def audit_library(archive, age, targets, author, args, cell_writer, donor_writer):
    rna, hto, scope = LIBRARIES[age]
    bc = match_member(archive, rna, ("barcodes.tsv.gz",))
    ft = match_member(archive, rna, ("features.tsv.gz", "genes.tsv.gz"))
    mx = match_member(archive, rna, (".mtx.gz",))
    barcodes = unique_barcodes(table(archive, bc), bc)
    with member_text(archive, ft) as handle:
        ng = sum(1 for row in handle if row.strip())
    with member_text(archive, mx) as handle:
        dimensions = matrix_header(handle)
    if dimensions[:2] != (ng, len(barcodes)):
        raise ValueError(f"{rna}: inconsistent RNA matrix, feature and barcode dimensions")
    universe, counts, members = read_hto(archive, hto, targets)
    keys = {barcode_key(b) for b in barcodes}
    joined = len(universe & keys)
    if joined == 0:
        raise ValueError(f"{rna}/{hto}: no common barcodes")
    extra_author = {b for cohort, b in author if cohort == age} - keys
    if extra_author:
        raise ValueError(f"{age}: {len(extra_author)} author barcodes not in RNA matrix")
    donors, observed, labeled = Counter(), Counter(), Counter()
    agree, compared = 0, 0
    for col, barcode in enumerate(barcodes, 1):
        key = barcode_key(barcode)
        scores = counts.get(key, Counter())
        winners = scores.most_common(2)
        top, top_count = winners[0] if winners else ("", 0)
        total = sum(scores.values())
        fraction = top_count/total if total else 0
        if key not in universe:
            raw_call = "not_in_hto"
        elif top_count < args.min_tag_count:
            raw_call = "low_signal"
        elif fraction < args.min_fraction:
            raw_call = "ambiguous"
        else:
            raw_call = "singlet"
        inferred = top if raw_call == "singlet" else ""
        if args.author_calls:
            call, tag, label = author.get((age, key), ("no_author_call", "", ""))
            if call == "singlet" and inferred:
                compared += 1
                agree += int(tag == inferred)
        else:
            call, tag, label = raw_call, inferred, ""
        observed[call] += 1
        subject = f"GSE234197:{rna}:{tag}" if tag else ""
        arm = targets[tag][1] if tag else ""
        if tag:
            donors[tag] += 1
            if label:
                labeled[tag] += 1
        cell_writer.writerow((age, rna, hto, col, barcode, raw_call, inferred, top_count, total,
                              call, tag, subject, arm, label))
    for tag, (_, arm) in sorted(targets.items()):
        donor_writer.writerow((age, scope, rna, hto, tag, arm, f"GSE234197:{rna}:{tag}",
                               donors[tag], labeled[tag]))
    return {
        "age_group": age, "scope": scope, "rna_gsm": rna, "hto_gsm": hto,
        "rna_members": [m.name for m in (bc, ft, mx)], "hto_members": members,
        "rna_dimensions": dimensions, "hto_barcodes": len(universe),
        "rna_hto_barcode_overlap": joined, "call_counts_on_rna_barcodes": dict(observed),
        "observed_tags_with_assigned_cells_by_arm": {
            arm: sum(donors[tag] > 0 for tag, (_, group) in targets.items() if group == arm)
            for arm in ("control", "case")
        }, "assigned_cells_with_author_cell_type": sum(labeled.values()),
        "author_singlets_with_independent_raw_call": compared,
        "matching_raw_and_author_singlet_calls": agree,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--tag-map", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--author-calls", type=Path)
    parser.add_argument("--min-tag-count", type=int, default=20)
    parser.add_argument("--min-fraction", type=float, default=.90)
    args = parser.parse_args()
    if args.min_tag_count < 1 or not .5 < args.min_fraction <= 1:
        parser.error("Require positive tag count and a tag fraction above 0.5 and at most 1")
    targets = tag_map(args.tag_map)
    author = read_author(args.author_calls, targets)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir) as temp:
        folder = Path(temp)
        with tarfile.open(args.archive, "r:*") as archive, gzip.open(
                folder / "cell_tags.tsv.gz", "wt", newline="") as cells, (
                folder / "donor_support.tsv").open("w", newline="") as support:
            cw = csv.writer(cells, delimiter="\t", lineterminator="\n")
            dw = csv.writer(support, delimiter="\t", lineterminator="\n")
            cw.writerow(("age_group", "rna_gsm", "hto_gsm", "column_index", "barcode", "raw_call",
                         "raw_singlet_tag", "top_tag_count", "total_mapped_tag_count", "classification",
                         "tag", "subject_id", "arm", "author_cell_type"))
            dw.writerow(("age_group", "scope", "rna_gsm", "hto_gsm", "tag", "arm", "subject_id",
                         "assigned_rna_cells", "assigned_cells_with_author_cell_type"))
            reports = [audit_library(archive, age, targets, author, args, cw, dw) for age in LIBRARIES]
        report = {
            "series": "GSE234197", "day": 14, "archive": str(args.archive),
            "workbook": str(args.tag_map), "author_calls": str(args.author_calls) if args.author_calls else None,
            "assignment_basis": "author TSV" if args.author_calls else "provisional dominant-tag rule",
            "support_definition": "Distinct nonempty tags scoped to each day-14 GEX pool, before cell-type QC. "
                                  "A provisional tag count does not verify final donor eligibility.",
            "min_top_tag_count": args.min_tag_count, "min_top_fraction_of_mapped_tags": args.min_fraction,
            "cell_type_status": ("author labels recorded where supplied" if any(
                r["assigned_cells_with_author_cell_type"] for r in reports)
                else "unavailable in supplied files; donor-by-cell-type support remains unresolved"),
            "libraries": reports,
        }
        (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
        for name in ("cell_tags.tsv.gz", "donor_support.tsv", "audit.json"):
            (folder / name).replace(args.out_dir / name)


if __name__ == "__main__":
    main()
