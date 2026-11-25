"""Prepare the GSE312644 wild-type dorsal-skin feasibility cohort.

Retains six independently measured animals and the registered ortholog panel.
Counts and detected features are accumulated in bounded Matrix Market chunks.
Cell types use frozen marker rules and should be interpreted as exploratory.
Quality control recomputes depth, detected features, and mitochondrial burden
from the matrices. The author doublet labels are unavailable in the exports.
The source contains three additional S100a4 knockout libraries outside this run.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import shutil
from itertools import islice
from pathlib import Path
from typing import Sequence
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np


# GEO https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE312644
# Wang et al. https://doi.org/10.3389/fimmu.2025.1744860
# The public samples use separately sequenced animals and GRCm39.
LIBRARIES = (
    ("GSM9350730", "sham_1", 0, 96455644),
    ("GSM9350731", "sham_2", 0, 111237295),
    ("GSM9350732", "sham_3", 0, 120074853),
    ("GSM9350733", "PSO_1", 1, 132386916),
    ("GSM9350734", "PSO_2", 1, 144562443),
    ("GSM9350735", "PSO_3", 1, 108640520),
)
DOWNLOAD_URL = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9350nnn/{accession}/suppl/{file}"
DOWNLOAD_ENDPOINT = "https://www.ncbi.nlm.nih.gov/geo/download/?"
MOUSE_GTF_URL = (
    "https://ftp.ensembl.org/pub/release-113/gtf/mus_musculus/Mus_musculus.GRCm39.113.gtf.gz"
)
MARKERS = {
    "keratinocyte": ("KRT14", "KRT1", "KRT10", "DSP", "KRT19"),
    "fibroblast": ("COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA"),
    "endothelial": ("PECAM1", "CDH5", "CLDN5"),
    "T": ("CD3D", "CD3E"),
    "myeloid": ("LST1", "TYROBP", "AIF1"),
}
GROSS_MAP = {
    "keratinocyte": "epithelial",
    "fibroblast": "mesenchymal",
    "endothelial": "endothelial",
    "T": "immune",
    "myeloid": "immune",
    "unresolved": "unresolved",
}
NORMALIZERS = ("RPL32", "RPS18", "RPS27A", "RPS6", "RPLP0", "RPL13A", "RPL37A", "RPL11")


def marker_labels(matrix: np.ndarray, genes: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Label captured cells with species-independent fixed ortholog marker panels."""
    positions = {name: index for index, name in enumerate(genes)}
    required = set(NORMALIZERS) | {gene for panel in MARKERS.values() for gene in panel}
    if missing := required.difference(positions):
        raise ValueError(f"Marker classifier requires {sorted(missing)}")
    background = matrix[:, [positions[gene] for gene in NORMALIZERS]].sum(axis=1)
    scores = []
    for panel in MARKERS.values():
        values = matrix[:, [positions[gene] for gene in panel]]
        score = np.log1p(values * (100.0 / np.maximum(background, 1))[:, None]).mean(axis=1)
        score[((values > 0).sum(axis=1) < 2) | (background == 0)] = 0.0
        scores.append(score)
    scores = np.column_stack(scores)
    best = np.argmax(scores, axis=1)
    ordered = np.sort(scores, axis=1)
    accepted = (ordered[:, -1] >= 0.5) & ((ordered[:, -1] - ordered[:, -2]) >= 0.3)
    family = np.where(accepted, np.array(tuple(MARKERS))[best], "unresolved")
    return np.array([GROSS_MAP[label] for label in family]), family


def _fetch(path, urls, *, expected_bytes=None, download):
    if path.exists() and path.stat().st_size > 0 and (
        expected_bytes is None or path.stat().st_size == expected_bytes
    ):
        return path
    if not download:
        raise ValueError(f"Missing or incomplete source file {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".gz.partial")
    attempts = []
    for url in urls:
        try:
            request = Request(url, headers={"User-Agent": "scDECODE public GEO benchmark"})
            with urlopen(request, timeout=45) as response, partial.open("wb") as output:
                content_length = response.headers.get("Content-Length")
                shutil.copyfileobj(response, output, length=1024 * 1024)
            declared = expected_bytes if expected_bytes is not None else (
                int(content_length) if content_length else None
            )
            if declared is not None and partial.stat().st_size != declared:
                raise ValueError("Download length disagrees with the source declaration")
        except (OSError, ValueError) as error:
            attempts.append(str(error))
            partial.unlink(missing_ok=True)
            continue
        partial.replace(path)
        return path
    raise ValueError(f"Could not retrieve {path.name}: {'; '.join(attempts)}")


def _source(cache, accession, name, kind, expected_bytes, download):
    file = f"{accession}_{name}_{kind}.gz"
    endpoint = DOWNLOAD_ENDPOINT + urlencode({"acc": accession, "format": "file", "file": file})
    direct = DOWNLOAD_URL.format(accession=accession, file=file)
    return _fetch(cache / file, (direct, endpoint), expected_bytes=expected_bytes, download=download)


def _tabular(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle, delimiter="\t"))


def _mouse_gene_names(path: Path, panel: Sequence[str]) -> tuple[str | None, ...]:
    """Resolve release-113 mouse stable IDs to unique official mouse symbols."""
    id_pattern = re.compile(r'gene_id "([^"]+)"')
    name_pattern = re.compile(r'gene_name "([^"]+)"')
    wanted = set(panel)
    names_by_id = {}
    ids_by_name = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t", maxsplit=8)
            if len(fields) != 9 or fields[2] != "gene":
                continue
            gid, name = id_pattern.search(fields[8]), name_pattern.search(fields[8])
            if gid is None or name is None:
                continue
            stable = gid.group(1).split(".")[0]
            symbol = name.group(1)
            ids_by_name.setdefault(symbol, set()).add(stable)
            if stable in wanted:
                names_by_id[stable] = symbol
    if not names_by_id:
        raise ValueError("The mouse GTF does not resolve any registry mouse gene IDs")
    return tuple(
        symbol if symbol is not None and ids_by_name[symbol] == {gene} else None
        for gene in panel for symbol in [names_by_id.get(gene)]
    )


def _matrix_path(path, feature_ids, mitochondrial, barcodes, panel, chunk_entries):
    id_to_row = {gene: index for index, gene in enumerate(feature_ids)}
    row_to_panel = np.full(len(feature_ids), -1, dtype=int)
    present = np.array([gene in id_to_row for gene in panel])
    for column, gene in enumerate(panel):
        if present[column]:
            row_to_panel[id_to_row[gene]] = column
    retained = np.zeros((len(barcodes), len(panel)), dtype=np.int32)
    molecules = np.zeros(len(barcodes), dtype=np.int64)
    n_genes = np.zeros(len(barcodes), dtype=np.int64)
    mt = np.zeros(len(barcodes), dtype=np.int64)
    with gzip.open(path, "rb") as handle:
        signature = handle.readline().lower().split()
        if signature != [b"%%matrixmarket", b"matrix", b"coordinate", b"integer", b"general"]:
            raise ValueError(f"Unexpected Matrix Market format in {path.name}")
        dimensions = next(line for line in handle if not line.startswith(b"%"))
        rows, columns, entries = map(int, dimensions.split())
        if (rows, columns) != (len(feature_ids), len(barcodes)):
            raise ValueError(f"Matrix dimensions disagree with feature and barcode files for {path.name}")
        seen = 0
        while lines := list(islice(handle, chunk_entries)):
            values = np.fromstring(b"".join(lines), dtype=np.int64, sep=" ")
            if len(values) != 3 * len(lines):
                raise ValueError(f"Invalid count records in {path.name}")
            row, col, value = values.reshape(-1, 3).T
            row, col = row - 1, col - 1
            if (
                row.min() < 0 or row.max() >= rows or col.min() < 0 or col.max() >= columns or
                value.min() < 0 or value.max() > np.iinfo(np.int32).max
            ):
                raise ValueError(f"Invalid feature, barcode, or count values in {path.name}")
            np.add.at(molecules, col, value)
            np.add.at(n_genes, col[value > 0], 1)
            is_mt = mitochondrial[row]
            np.add.at(mt, col[is_mt], value[is_mt])
            target = row_to_panel[row]
            selected = target >= 0
            np.add.at(retained, (col[selected], target[selected]), value[selected])
            seen += len(lines)
        if seen != entries:
            raise ValueError(f"Expected {entries} count records in {path.name}, read {seen}")
    # Match the publication's recorded count/feature/mitochondrial thresholds.
    qc = (molecules >= 1000) & (n_genes >= 500) & (mt < 0.15 * molecules)
    return retained[qc], present, len(barcodes)


def prepare(cache, registry, output, *, mouse_gtf=None, download=False, chunk_entries=250000):
    if chunk_entries < 1:
        raise ValueError("A positive Matrix Market record chunk size is required")
    cache.mkdir(parents=True, exist_ok=True)
    with registry.open(encoding="utf-8", newline="") as handle:
        orthologs = list(csv.DictReader(handle, delimiter="\t"))
    genes = tuple(row["symbol"] for row in orthologs)
    stable_ids = tuple(row["mouse"] for row in orthologs)
    if len(set(genes)) != len(genes) or len(set(stable_ids)) != len(stable_ids):
        raise ValueError("Registry symbols and mouse Ensembl IDs must be unique")
    gtf = _fetch(
        cache / "Mus_musculus.GRCm39.113.gtf.gz" if mouse_gtf is None else mouse_gtf,
        (MOUSE_GTF_URL,), download=download,
    )
    panel = _mouse_gene_names(gtf, stable_ids)
    matrices, observations, present_all, audit = [], [], [], []
    for accession, name, condition, expected_bytes in LIBRARIES:
        features_path = _source(cache, accession, name, "features.tsv", None, download)
        barcode_path = _source(cache, accession, name, "barcodes.tsv", None, download)
        counts_path = _source(cache, accession, name, "matrix.mtx", expected_bytes, download)
        features = _tabular(features_path)
        barcodes = [row[0] for row in _tabular(barcode_path)]
        feature_ids = [row[0] for row in features]
        mitochondrial = np.array([row[1].lower().startswith("mt-") for row in features])
        if len(set(barcodes)) != len(barcodes) or len(set(feature_ids)) != len(feature_ids):
            raise ValueError(f"{accession} has duplicate barcodes or feature IDs")
        matrix, present, input_count = _matrix_path(
            counts_path, feature_ids, mitochondrial, barcodes, panel, chunk_entries
        )
        if not np.any(present):
            raise ValueError(f"No curated mouse gene symbols in the feature rows for {accession}")
        gross, family = marker_labels(matrix, genes)
        matrices.append(matrix)
        observations.append(np.column_stack((
            np.full(len(matrix), accession), np.full(len(matrix), condition), gross, family
        )))
        present_all.append(present)
        audit.append((accession, condition, input_count, len(matrix), int((family == "unresolved").sum())))
        print(f"{accession}: {len(matrix):,}/{input_count:,} QC cells, "
              f"{audit[-1][-1]:,} unresolved, {int(present.sum())}/{len(genes)} panel genes", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.partial")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            genes=np.array(genes),
            mouse_matrix=np.concatenate(matrices),
            mouse_cells=np.concatenate(observations),
            mouse_present=np.logical_and.reduce(present_all),
            mouse_source_symbols=np.array([symbol if symbol is not None else "" for symbol in panel]),
            mouse_study=np.array("GSE312644"),
            mouse_assay=np.array("BD Rhapsody WTA"),
            mouse_phenotype=np.array("wild-type IMQ vs Vaseline sham"),
            audit_columns=np.array(("accession", "condition", "input_cells", "qc_cells", "unresolved")),
            audit=np.array(audit),
        )
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/.gse312644_raw"))
    parser.add_argument("--registry", type=Path, default=Path("experiments/ensembl113_psoriasis.tsv"))
    parser.add_argument("--output", type=Path, default=Path("data/gse312644_subset.npz"))
    parser.add_argument("--mouse-gtf", type=Path, help="Ensembl release 113 GRCm39 gene annotation (.gtf.gz)")
    parser.add_argument("--download", action="store_true", help="Retrieve missing public GEO files")
    parser.add_argument("--chunk-entries", type=int, default=250000)
    args = parser.parse_args()
    prepare(args.cache, args.registry, args.output, mouse_gtf=args.mouse_gtf,
            download=args.download, chunk_entries=args.chunk_entries)


if __name__ == "__main__":
    main()
