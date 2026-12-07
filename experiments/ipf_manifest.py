"""Build a metadata-only library manifest for the IPF / bleomycin benchmark.

Input files are unmodified GEO family SOFT files, plain or gzip-compressed.
Each row represents a GEO Sample. Eligible rows sharing a biological subject
count once. A multiplexed library needs an author barcode-to-subject assignment
before its donors and experimental arms can be counted.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


SERIES = {
    "GSE136831": ("Adams", "human", "primary"),
    "GSE135893": ("Habermann", "human", "primary"),
    "GSE141259": ("Strunz", "mouse", "primary"),
    "GSE234197": ("Truchi", "mouse", "primary or age sensitivity"),
    "GSE111664": ("Aran", "mouse", "sensitivity"),
}
FIELDS = (
    "series", "study", "species", "sample_id", "title", "specimen_code", "subject_id", "subject_evidence",
    "annotation_subject_alias",
    "arm", "diagnosis_or_treatment", "age", "age_group", "sex", "collection_day",
    "tissue", "assay", "scope", "retention", "reason", "source_name", "characteristics",
)


def read_soft(path, expected_series):
    """Read only header metadata, ignoring embedded platform and expression tables."""
    opener = gzip.open if path.suffix == ".gz" else open
    samples = {}
    members = set()
    record = None
    series = set()
    in_series = False
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.startswith("^"):
                entity, _, accession = line.rstrip().partition(" = ")
                record = None
                in_series = entity == "^SERIES"
                if in_series:
                    series.add(accession)
                if entity == "^SAMPLE":
                    if not re.fullmatch(r"GSM\d+", accession) or accession in samples:
                        raise ValueError(f"{path.name}: invalid or duplicate sample {accession!r}")
                    record = defaultdict(list)
                    samples[accession] = record
            elif in_series and line.startswith("!Series_sample_id = "):
                members.add(line.rstrip().split(" = ", 1)[1])
            elif record is not None and line.startswith("!Sample_") and " = " in line:
                key, value = line.rstrip("\r\n").split(" = ", 1)
                record[key.removeprefix("!Sample_")].append(value.strip())
    if series != {expected_series}:
        raise ValueError(f"{path.name}: expected {expected_series}, found {sorted(series)}")
    if not samples or (members and members != set(samples)):
        raise ValueError(f"{path.name}: incomplete or inconsistent sample membership")
    return samples


def characteristics(sample):
    result = defaultdict(list)
    for value in sample.get("characteristics_ch1", []):
        key, separator, item = value.partition(":")
        if separator:
            key = re.sub(r"[^a-z0-9]+", " ", key.lower()).strip()
            if item.strip() and item.strip() not in result[key]:
                result[key].append(item.strip())
    return result


def field(values, *names):
    for name in names:
        if values.get(name):
            return " | ".join(values[name])
    return ""


def status(row, retention, reason):
    row.update(retention=retention, reason=reason)
    return row


def make_row(series, accession, sample):
    study, species, scope = SERIES[series]
    chars = characteristics(sample)
    source = field(sample, "source_name_ch1")
    title = field(sample, "title")
    row = dict.fromkeys(FIELDS, "")
    row.update(
        series=series, study=study, species=species, sample_id=accession, title=title,
        age=field(chars, "age", "age at harvest", "age weeks"),
        sex=field(chars, "sex", "gender"),
        tissue=field(chars, "tissue", "tissue type", "organ") or source,
        assay=field(sample, "library_strategy", "type"),
        scope=scope, source_name=source,
        characteristics=json.dumps(sample.get("characteristics_ch1", []), ensure_ascii=False),
    )
    return row, chars


def soft_path(directory, series):
    matches = sorted(
        path for path in directory.rglob(f"{series}*.soft*")
        if path.name in {f"{series}_family.soft.gz", f"{series}_family.soft",
                         f"{series}.soft.gz", f"{series}.soft"}
    )
    if len(matches) > 1:
        raise ValueError(f"Multiple candidate SOFT files for {series}: {matches}")
    return matches[0] if matches else None


def qualify_subject(row, subject, evidence):
    row["subject_id"] = f"{row['series']}:{subject}"
    row["subject_evidence"] = evidence


def human_sample(row, chars, habermann_diagnoses):
    diagnosis = field(chars, "diagnosis", "disease", "disease state", "disease status",
                      "condition", "disease category", "pathology")
    row["diagnosis_or_treatment"] = diagnosis
    # A VUILD identifier refers to a donor, while PF describes several diagnoses.
    if row["series"] == "GSE136831":
        donor = re.fullmatch(r"([0-9]+[A-Za-z]*)\s+scRNAseq", row["title"], re.I)
    else:
        donor = re.fullmatch(r"Lung Biopsy,\s*[^,]+,\s*([A-Za-z]+[0-9]+(?:-\d+)?)",
                             row["title"], re.I)
    if donor:
        row["specimen_code"] = donor.group(1)
        # Multiple biopsies can share the base donor code, e.g. VUILD59-2.
        qualify_subject(row, donor.group(1).split("-")[0], "Study donor code in GEO Sample title")
    subject = field(chars, "donor id", "patient id", "subject id", "individual id",
                    "donor", "patient", "subject", "individual")
    if subject and " | " not in subject and subject.lower() not in {"na", "none", "unknown"}:
        qualify_subject(row, subject, "GEO donor/patient characteristic")
    if row["series"] == "GSE135893" and row["subject_id"]:
        # Only this deposited donor has a documented SOFT vs cell-table spelling.
        if row["sample_id"] == "GSM4037323" and row["specimen_code"] == "VUHD71":
            row["annotation_subject_alias"] = "VUHD071"
        key = (row["annotation_subject_alias"] or row["subject_id"].split(":", 1)[1]).casefold()
        if key not in habermann_diagnoses:
            key = row["subject_id"].split(":", 1)[1].casefold()
        if key in habermann_diagnoses:
            subtype = habermann_diagnoses[key]
            if (re.search(r"\b(control|normal|non[- ]?fibrotic)\b", diagnosis, re.I)
                    and not re.search(r"\b(control|normal|non[- ]?fibrotic)\b", subtype, re.I)):
                raise ValueError(f"{row['subject_id']}: control status conflicts with clinical supplement")
            diagnosis = subtype
            row["diagnosis_or_treatment"] = subtype
    description = diagnosis or f"{row['title']} {row['source_name']}"
    if re.search(r"\b(non[- ]?ipf|non[- ]?idiopathic)\b", description, re.I):
        return status(row, "excluded", f"Explicit non-IPF diagnosis: {diagnosis}")
    if re.search(r"\b(ipf|idiopathic pulmonary fibrosis)\b", description, re.I):
        row["arm"] = "case"
    elif re.search(r"\b(control|healthy|normal|unaffected|non[- ]?fibrotic)\b",
                   description, re.I):
        row["arm"] = "control"
    elif row["series"] == "GSE135893" and re.search(r"\b(pulmonary fibrosis|pf)\b", description, re.I):
        return status(row, "unresolved", "PF includes several diagnoses; exact diagnosis required by donor")
    elif diagnosis and diagnosis.lower() not in {"na", "unknown", "not available"}:
        return status(row, "excluded", f"Diagnosis outside the IPF–control contrast: {diagnosis}")
    else:
        return status(row, "unresolved", "No explicit IPF or nonfibrotic control designation")
    if not row["subject_id"]:
        return status(row, "unresolved", "Public subject ID or specimen-to-subject mapping required")
    return status(row, "eligible", "IPF or nonfibrotic control with a subject identifier")


def truchi_sample(row, chars):
    designation = " ".join([row["title"], row["source_name"], field(chars, "assay", "library type")])
    if age := re.search(r"\b(young|aged|old)\b", f"{row['age']} {designation}", re.I):
        row["age_group"] = "young" if age.group(1).lower() == "young" else "aged"
        row["scope"] = "primary" if row["age_group"] == "young" else "sensitivity"
    row["diagnosis_or_treatment"] = field(chars, "treatment", "condition")
    stage = field(chars, "stage", "day", "timepoint")
    day = re.search(r"\b(?:day\s*|d)(\d+)\b", f"{row['title']} {stage}", re.I)
    if day:
        row["collection_day"] = day.group(1)
    if re.search(r"\b(hto|hashtag|hashing|cellplex|antibody capture)\b", designation, re.I):
        row["assay"] = "hashtag oligonucleotide"
        return status(row, "excluded", "Tag-only library; retain as a demultiplexing resource")
    if day and row["collection_day"] != "14":
        return status(row, "excluded", "Collection outside day 14")
    return status(row, "unresolved",
                  "Multiplexed RNA library; requires author barcode-to-mouse, age, arm and day assignments")


def mouse_sample(row, chars):
    title = row["title"]
    descriptor = " ".join([title, row["source_name"], row["tissue"],
                           field(chars, "cell type", "cell population", "sample type")])
    if re.search(r"\b(epcam|sorted|enriched|cd45\s*[+-]|cd31\s*[+-])", descriptor, re.I):
        return status(row, "excluded", "Lineage-enriched or sorted input outside the whole-lung comparison")
    if row["series"] == "GSE141259":
        experiment = field(chars, "experiment").lower()
        if experiment != "whole_lung" or not title.lower().startswith("wlung_"):
            if experiment or title.lower().startswith("hires_"):
                return status(row, "excluded", "Outside the whole_lung experiment")
            return status(row, "unresolved", "Whole-lung experiment not identified")
    treatment = field(chars, "treatment", "condition", "group", "treatment group")
    row["diagnosis_or_treatment"] = treatment
    label = re.sub(r"[_-]", " ", f"{title} {treatment}")
    if re.search(r"\b(bleo(?:mycin)?|blm)\b", label, re.I):
        row["arm"] = "case"
    elif re.search(r"\b(pbs|saline|control|baseline|vehicle|untreated)\b", label, re.I):
        row["arm"] = "control"
    elif row["series"] == "GSE141259" and re.match(r"wlung_d(?:ay)?\d+(?:_|\s|$)", title, re.I):
        row["arm"] = "case"
    else:
        return status(row, "unresolved", "Could not identify bleomycin or control arm")
    if not treatment:
        if row["arm"] == "case":
            row["diagnosis_or_treatment"] = "bleomycin"
        else:
            row["diagnosis_or_treatment"] = "PBS" if row["series"] == "GSE141259" else "baseline"
    timepoint = field(chars, "injury timecourse", "day", "days", "time point", "timepoint", "time after treatment")
    row["collection_day"] = timepoint
    if match := re.search(r"\b(?:day\s*|d\s*)(\d+)\b|\b(\d+)\s*(?:days?|d)\b",
                          f"{timepoint} {label}", re.I):
        row["collection_day"] = match.group(1) or match.group(2)
    if row["series"] == "GSE111664":
        match = re.fullmatch(r"(Control|Bleomycin)_(\d+)(?:_\d+)?", title, re.I)
        if match:
            # The control animal numbered 1 was sequenced in two libraries.
            qualify_subject(row, f"{match.group(1).lower()}_{match.group(2)}",
                            "Study animal code in title; final technical library suffix omitted")
            if not row["collection_day"] and row["arm"] == "case":
                # Aran et al. GSE111664 design, measured 14 days after bleomycin.
                row["collection_day"] = "14"
    elif row["series"] == "GSE141259":
        match = re.match(r"^(wlung_(?:PBS|d(?:ay)?\d+)_\d+)(?:\s|$)", title, re.I)
        if match:
            qualify_subject(row, match.group(1), "Whole-lung mouse code in GEO title")
    if row["arm"] == "case":
        if not row["collection_day"].isdigit():
            return status(row, "unresolved", "Bleomycin collection day unresolved")
        if int(row["collection_day"]) != 14:
            return status(row, "excluded", "Bleomycin collection outside day 14")
    subject = field(chars, "mouse id", "animal id", "donor id", "individual id")
    if subject and " | " not in subject and subject.lower() not in {"na", "n/a", "none", "unknown"}:
        qualify_subject(row, subject, "GEO animal identifier")
    if not row["subject_id"]:
        return status(row, "unresolved", "Individual mouse identifier or original library mapping required")
    return status(row, "eligible", "Whole-lung mouse in the target treatment contrast")


def classify(series, accession, sample, habermann_diagnoses):
    row, chars = make_row(series, accession, sample)
    organism = field(sample, "organism_ch1")
    expected = "Homo sapiens" if row["species"] == "human" else "Mus musculus"
    if organism and organism != expected:
        return status(row, "unresolved", f"Organism differs from expected {expected}: {organism}")
    if row["species"] == "human":
        return human_sample(row, chars, habermann_diagnoses)
    if series == "GSE234197":
        return truchi_sample(row, chars)
    return mouse_sample(row, chars)


def read_diagnoses(path, subject_column, diagnosis_column):
    """Read an optional author-reported donor diagnosis table (CSV/TSV, optionally gzip)."""
    if path is None:
        return {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter="\t" if "\t" in header else ",")
        if not {subject_column, diagnosis_column} <= set(reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing {subject_column!r} or {diagnosis_column!r} column")
        diagnoses = {}
        for entry in reader:
            subject = re.sub(r"-\d+$", "", (entry[subject_column] or "").strip()).casefold()
            diagnosis = (entry[diagnosis_column] or "").strip()
            if not subject or diagnosis.casefold() in {"", "na", "n/a", "nan", "unknown"}:
                continue
            previous = diagnoses.setdefault(subject, diagnosis)
            if previous.casefold() != diagnosis.casefold():
                raise ValueError(f"{path.name}: more than one diagnosis for {subject}")
    if not diagnoses:
        raise ValueError(f"{path.name}: no nonempty source diagnoses")
    return diagnoses


def summarize(rows):
    units = defaultdict(list)
    for row in rows:
        if row["retention"] == "eligible":
            if not row["subject_id"] or row["arm"] not in {"control", "case"}:
                raise ValueError(f"{row['sample_id']}: eligible sample lacks subject or arm")
            units[row["subject_id"]].append(row)
    for subject, libraries in units.items():
        if len({(r["arm"], r["scope"]) for r in libraries}) > 1:
            raise ValueError(f"{subject}: conflicting arm or analysis scope across samples")
    counts = Counter((libs[0]["scope"], libs[0]["arm"]) for libs in units.values())
    return {
        "geo_samples": len(rows),
        "retention_counts": dict(sorted(Counter(r["retention"] for r in rows).items())),
        "eligible_distinct_subjects": len(units),
        "eligible_subjects_by_scope_and_arm": [
            {"scope": scope, "arm": arm, "subjects": count}
            for (scope, arm), count in sorted(counts.items())
        ],
        "repeated_libraries": {
            subject: [r["sample_id"] for r in libraries]
            for subject, libraries in units.items() if len(libraries) > 1
        },
        "unresolved_reasons": dict(sorted(Counter(
            r["reason"] for r in rows if r["retention"] == "unresolved"
        ).items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soft-dir", type=Path, required=True, help="Directory containing family SOFT inputs")
    parser.add_argument("--output", type=Path, required=True, help="Library manifest TSV")
    parser.add_argument("--status", type=Path, required=True, help="Metadata coverage and donor counts JSON")
    parser.add_argument("--habermann-metadata", type=Path, help="Optional author diagnosis CSV/TSV or gzip")
    parser.add_argument("--subject-column", default="subject_id", help="Subject code column in the diagnosis table")
    parser.add_argument("--diagnosis-column", default="diagnosis", help="Exact clinical diagnosis column")
    args = parser.parse_args()
    if not args.soft_dir.is_dir():
        parser.error(f"Missing SOFT directory: {args.soft_dir}")
    if args.output.resolve() == args.status.resolve():
        parser.error("--output and --status must refer to different files")
    all_rows = []
    reports = {}
    diagnoses = read_diagnoses(args.habermann_metadata, args.subject_column, args.diagnosis_column)
    for series in SERIES:
        path = soft_path(args.soft_dir, series)
        if path is None:
            reports[series] = {"input_status": "missing", "reason": "Series family SOFT file unavailable"}
            continue
        samples = read_soft(path, series)
        rows = [classify(series, gsm, sample, diagnoses) for gsm, sample in samples.items()]
        reports[series] = {"input_status": "read", "input_path": str(path), **summarize(rows)}
        if series == "GSE135893" and diagnoses:
            reports[series]["clinical_metadata"] = {
                "path": str(args.habermann_metadata), "subject_column": args.subject_column,
                "diagnosis_column": args.diagnosis_column, "distinct_subjects": len(diagnoses),
                "linked_subjects": len(diagnoses.keys() & {
                    key.casefold() for row in rows if row["subject_id"]
                    for key in (row["subject_id"].split(":", 1)[1], row["annotation_subject_alias"]) if key
                }),
            }
        all_rows.extend(rows)
    for path in (args.output, args.status):
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    report = {
        "unit": "Distinct biological subject within series, after metadata eligibility rules",
        "scope": "Library metadata, including supplied author diagnoses. Counts precede matrix linkage, cross-study identity review and cell-level QC.",
        "series": reports,
    }
    args.status.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
