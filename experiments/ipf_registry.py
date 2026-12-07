"""Freeze Ensembl 113 human–mouse one-to-one orthologs and human Hallmark 2025.1.Hs.

fetch --cache DIR obtains the dated BioMart archive and MSigDB reference data.
fetch --route ftp --cache DIR uses both release-113 Compara homology tables and
the release-matched human and mouse GTFs. Transfers can be resumed in place.
fetch --route martdump uses compact tables from the published release-113 SQL
dump of Ensembl Genes BioMart. Both FTP routes use the same gene annotations.
build --cache DIR --output DIR runs offline. The optional --eligible TSV is a
discovery-only allow-list of ortholog_id (human Ensembl gene ID), optionally
stratified by cell_type. Supply no expression values or replication data.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from itertools import chain
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

if __package__:
    from .ipf_intake import fetch_file, study_lock, write_json
else:
    from ipf_intake import fetch_file, study_lock, write_json


MART = "https://oct2024.archive.ensembl.org/biomart/martservice"
FTP = "https://ftp.ensembl.org/pub/release-113"
HGTF = "Homo_sapiens.GRCh38.113.gtf.gz"
MGTF = "Mus_musculus.GRCm39.113.gtf.gz"
COMPARA = ("Compara.113.protein_default.homologies.tsv", "Compara.113.ncrna_default.homologies.tsv")
PARTITIONS = {**{name: ("homo_sapiens", name) for name in COMPARA},
              **{f"mus_musculus.{name}": ("mus_musculus", name) for name in COMPARA}}
SQL_SCHEMA = "ensembl_mart_113.sql.gz"
HGENE_TABLE = "hsapiens_gene_ensembl__gene__main"
HM_TABLE = "hsapiens_gene_ensembl__homolog_mmusculus__dm"
GMT_NAME = "h.all.v2025.1.Hs.symbols.gmt"
GMT_URL = "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Hs/" + GMT_NAME
HUMAN = "hsapiens_gene_ensembl"
MOUSE = "mmusculus_gene_ensembl"
QUERY_TABLES = {
    "human_symbols.tsv": (HUMAN, ("ensembl_gene_id", "external_gene_name")),
    "mouse_symbols.tsv": (MOUSE, ("ensembl_gene_id", "external_gene_name")),
    "homologies.tsv": (HUMAN, ("ensembl_gene_id", "mmusculus_homolog_ensembl_gene",
                               "mmusculus_homolog_orthology_type")),
}


def sources(route="biomart"):
    if route in {"ftp", "martdump"}:
        items = {HGTF: f"{FTP}/gtf/homo_sapiens/{HGTF}", MGTF: f"{FTP}/gtf/mus_musculus/{MGTF}",
                 GMT_NAME: GMT_URL}
        if route == "ftp":
            items.update({local: f"{FTP}/tsv/ensembl-compara/homologies/{species}/{base}"
                          for local, (species, base) in PARTITIONS.items()})
        else:
            for name in (SQL_SCHEMA, HGENE_TABLE+".txt.gz", HM_TABLE+".txt.gz"):
                items[name] = f"{FTP}/mysql/ensembl_mart_113/{name}"
        return items
    if route != "biomart":
        raise ValueError(f"Unknown Ensembl reference route: {route}")
    items = {"registry.xml": MART + "?type=registry", GMT_NAME: GMT_URL}
    for name, (dataset, features) in QUERY_TABLES.items():
        query = ET.Element("Query", virtualSchemaName="default", formatter="TSV",
                           header="0", uniqueRows="1", completionStamp="1", datasetConfigVersion="0.6")
        body = ET.SubElement(query, "Dataset", name=dataset, interface="default")
        for attr in features:
            ET.SubElement(body, "Attribute", name=attr)
        items[name] = MART + "?" + urlencode({"query": ET.tostring(query, encoding="unicode")})
    return items


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def as_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def check_mart(path):
    root = ET.parse(path).getroot()
    if not any(n.get("database") == "ensembl_mart_113" for n in root.iter()):
        raise ValueError(f"{path}: response does not identify the release-113 genes mart")


def mart_rows(path, width):
    complete = False
    count = 0
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row:
                continue
            if complete:
                raise ValueError(f"{path.name}: data following BioMart completion stamp")
            if row == ["[success]"]:
                complete = True
                continue
            if len(row) != width:
                raise ValueError(f"{path.name}: unexpected BioMart response {row!r}")
            yield row
            count += 1
    if not complete or not count:
        raise ValueError(f"{path.name}: empty or incomplete BioMart response")


def pathways(path):
    result = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) < 3 or not row[0].startswith("HALLMARK_") or row[0] in result:
                raise ValueError(f"Invalid or duplicate MSigDB pathway {row[:1]}")
            genes = row[2:]
            if not all(genes) or len(set(genes)) != len(genes):
                raise ValueError(f"{row[0]}: blank or duplicate original member")
            result[row[0]] = genes
    if len(result) != 50:
        raise ValueError(f"The frozen Hallmark collection has 50 sets; file has {len(result)}")
    return result


def verified_cache(cache):
    info = json.loads((cache / "sources.json").read_text())
    route = info.get("route", "biomart")
    if set(info["files"]) != set(sources(route)):
        raise ValueError(f"Reference cache lacks current source set; run fetch --route {route} first")
    for name, url in sources(route).items():
        record = info["files"][name]
        if record["url"] != url or digest(cache / name) != record["sha256"]:
            raise ValueError(f"{name}: source URL or checksum differs from the frozen reference")
    if route == "biomart":
        check_mart(cache / "registry.xml")
    return info


def fetch(args):
    cache = args.cache
    with study_lock(cache):
        info = {}
        if (cache/"sources.json").exists():
            info = json.loads((cache/"sources.json").read_text())
            if info.get("route", "biomart") != args.route:
                raise ValueError("Existing cache uses another route; choose a new cache directory")
            if set(info["files"]) == set(sources(args.route)):
                verified_cache(cache)
                return
            if not set(info["files"]) < set(sources(args.route)):
                raise ValueError("Existing cache sources differ from the expected release and partition set")
        pending = cache/f"download-{args.route}.json"
        receipts = dict(info.get("files", {}))
        if pending.exists():
            receipts.update(json.loads(pending.read_text()))
        for name, url in sources(args.route).items():
            path = cache/name
            previous = receipts.get(name, {})
            if previous.get("url") == url and path.is_file() and digest(path) == previous.get("sha256"):
                print(f"Verified cached {name} ({path.stat().st_size:,} bytes)", flush=True)
                continue
            print(f"Fetching {name} from {url.split('?')[0]}", flush=True)
            checksum = fetch_file(url, path, args.timeout, attempts=3)
            if name == "registry.xml":
                check_mart(path)
            elif name == GMT_NAME:
                pathways(path)
            elif args.route == "biomart":
                for _ in mart_rows(path, len(QUERY_TABLES[name][1])):
                    pass
            elif name.endswith(".gz"):
                with gzip.open(path, "rb") as handle:
                    if not handle.readline():
                        raise ValueError(f"{name}: empty compressed reference")
            receipts[name] = {"url": url, "bytes": path.stat().st_size, "sha256": checksum}
            write_json(pending, receipts)
            print(f"Saved {name} ({path.stat().st_size:,} bytes)", flush=True)
        write_json(cache/"sources.json", {"route": args.route, "ensembl_release": 113,
                                         "msigdb_release": "2025.1.Hs", "files": receipts})


def gtf_symbols(path):
    gene_attribute = re.compile(r'(?:^|;\s*)gene_id "([^"]+)"')
    symbol_attribute = re.compile(r'(?:^|;\s*)gene_name "([^"]+)"')
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t", 8)
            if len(fields) != 9:
                raise ValueError(f"{path.name}: malformed GTF record")
            if fields[2] == "gene":
                gene = gene_attribute.search(fields[8])
                if not gene:
                    raise ValueError(f"{path.name}: missing gene_id on gene feature")
                symbol = symbol_attribute.search(fields[8])
                yield gene.group(1), symbol.group(1) if symbol else ""


def gene_symbols(path, id_pattern):
    symbols = {}
    by_symbol = defaultdict(set)
    records = gtf_symbols(path) if path.name.endswith(".gtf.gz") else mart_rows(path, 2)
    for gene, symbol in records:
        if not re.fullmatch(id_pattern, gene):
            raise ValueError(f"{path.name}: invalid Ensembl gene ID {gene!r}")
        if symbol and gene in symbols and symbols[gene] and symbols[gene] != symbol:
            raise ValueError(f"{gene}: conflicting symbols {symbols[gene]!r} and {symbol!r}")
        if symbol or gene not in symbols:
            symbols[gene] = symbol
        if symbol:
            by_symbol[symbol].add(gene)
    return symbols, by_symbol


def human_mouse_compara(path):
    """Parse the release-113 Compara gene-tree homology TSV for reference mouse."""
    with path.open("rt") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        required = ("gene_stable_id", "species", "homology_type", "homology_gene_stable_id", "homology_species")
        if not set(required).issubset(header) or len(header) != len(set(header)):
            raise ValueError(f"{path.name}: unexpected Compara header {header}")
        g1, s1, kind, g2, s2 = (header.index(column) for column in required)
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path.name}: truncated homology row")
            if row[s1] == "homo_sapiens" and row[s2] == "mus_musculus":
                yield row[g1], row[g2], row[kind]
            elif row[s2] == "homo_sapiens" and row[s1] == "mus_musculus":
                yield row[g2], row[g1], row[kind]


def mart_dump_orthologs(cache):
    # Column order is release-dependent. Read the actual deposited DDL.
    columns = {HGENE_TABLE: [], HM_TABLE: []}
    active = None
    with gzip.open(cache/SQL_SCHEMA, "rt", encoding="latin1") as handle:
        for line in handle:
            if line.startswith("CREATE TABLE "):
                match = re.match(r"CREATE TABLE `([^`]+)`", line)
                active = match.group(1) if match and match.group(1) in columns else None
            elif active and line.startswith(")"):
                active = None
            elif active:
                field = re.match(r"\s+`([^`]+)`\s+", line)
                if field:
                    columns[active].append(field.group(1))

    def select(table, names):
        positions = [columns[table].index(name) for name in names]
        with gzip.open(cache/(table+".txt.gz"), "rt", encoding="latin1") as handle:
            for number, line in enumerate(handle, 1):
                row = line.rstrip("\n\r").split("\t")
                if len(row) <= max(positions):
                    raise ValueError(f"{table}:{number}: incomplete SQL dump row")
                yield tuple(row[p] for p in positions)

    ids = {}
    for key, gene in select(HGENE_TABLE, ("gene_id_1020_key", "stable_id_1023")):
        if ids.setdefault(key, gene) != gene:
            raise ValueError(f"Release-113 Ensembl Mart human key {key} has multiple stable IDs")
    for key, mouse, kind in select(HM_TABLE, ("gene_id_1020_key", "stable_id_4016_r2", "description_4014")):
        if kind == "ortholog_one2one":
            if key not in ids or not re.fullmatch(r"ENSMUSG\d+", mouse):
                raise ValueError(f"Unresolved gene ID for mouse ortholog record {key}/{mouse}")
            yield ids[key], mouse, kind


def orthologs(rows, human, mouse):
    pairs = {}
    reverse = {}
    for h, m, kind in rows:
        if kind != "ortholog_one2one":
            continue
        if h not in human or m not in mouse:
            raise ValueError(f"Homology endpoints missing from the release-113 gene registry: {h}, {m}")
        if pairs.setdefault(h, m) != m or reverse.setdefault(m, h) != h:
            raise ValueError(f"Conflicting one-to-one assignment at {h}, {m}")
    if not pairs:
        raise ValueError("No human–mouse one-to-one records")
    return pairs


def masks(path, pairs):
    if path is None:
        return {None: set(pairs)}, False
    result = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        header = set(reader.fieldnames or [])
        if header not in ({"ortholog_id"}, {"ortholog_id", "cell_type"}):
            raise ValueError("Discovery allow-list columns must be ortholog_id and optionally cell_type")
        by_cell = "cell_type" in header
        for row in reader:
            gene, cell = row["ortholog_id"], row.get("cell_type")
            if gene not in pairs or (by_cell and not cell) or gene in result[cell]:
                raise ValueError(f"Invalid or duplicate discovery allow-list entry {row}")
            result[cell].add(gene)
    if not result:
        raise ValueError("Empty discovery allow-list")
    return result, by_cell


def tsv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def build(args):
    references = verified_cache(args.cache)
    route = references.get("route", "biomart")
    ftp = route in {"ftp", "martdump"}
    human, human_by_symbol = gene_symbols(args.cache/(HGTF if ftp else "human_symbols.tsv"), r"ENSG\d+(_PAR_Y)?")
    mouse, mouse_by_symbol = gene_symbols(args.cache/(MGTF if ftp else "mouse_symbols.tsv"), r"ENSMUSG\d+")
    if route == "ftp":
        records = chain.from_iterable(human_mouse_compara(args.cache/name) for name in PARTITIONS)
    elif route == "martdump":
        records = mart_dump_orthologs(args.cache)
    else:
        records = mart_rows(args.cache/"homologies.tsv", 3)
    pairs = orthologs(records, human, mouse)
    allowed, by_cell = masks(args.eligible, pairs)
    sets = pathways(args.cache/GMT_NAME)
    membership, coverage, weights = [], [], []
    for name, members in sorted(sets.items()):
        genes = []
        for symbol in members:
            ids = human_by_symbol.get(symbol, set())
            if len(ids) > 1:
                # Reject this individual membership, retaining its full candidates
                # and counting it in the original pathway denominator.
                membership.append((name, symbol, "", "", "ambiguous_human_symbol", "|".join(sorted(ids))))
                continue
            h = next(iter(ids), "")
            m = pairs.get(h, "")
            disposition = "mapped" if m else ("no_one_to_one_ortholog" if h else "unknown_human_symbol")
            membership.append((name, symbol, h, m, disposition, h))
            if m:
                genes.append(h)
        if len(genes) != len(set(genes)):
            raise ValueError(f"{name}: several original members map to the same ortholog")
        for cell, mask in sorted(allowed.items()):
            kept = sorted(mask.intersection(genes))
            passes = len(kept) >= 10 and 4 * len(kept) >= len(members)
            key = (cell, name) if by_cell else (name,)
            coverage.append((*key, len(members), len(genes), len(kept), len(kept)/len(members), int(passes)))
            if passes:
                weights.extend((*key, h, 1/len(kept)) for h in kept)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temporary:
        work = Path(temporary)
        tsv(work/"orthologs.tsv",
            ["ortholog_id", "human", "mouse", "human_gene_id", "human_symbol", "mouse_gene_id", "mouse_symbol",
             "human_symbol_unique", "mouse_symbol_unique"],
            ((h, h, m, h, human[h], m, mouse[m], len(human_by_symbol.get(human[h], ())) == 1,
              len(mouse_by_symbol.get(mouse[m], ())) == 1) for h, m in sorted(pairs.items())))
        tsv(work/"membership.tsv", ["pathway", "original_symbol", "human_gene_id", "mouse_gene_id", "status",
                                    "candidate_human_gene_ids"],
            membership)
        key_names = ["cell_type", "pathway"] if by_cell else ["pathway"]
        tsv(work/"pathway_coverage.tsv", key_names + ["original_members", "one_to_one_members", "eligible_members",
                                                      "original_fraction", "passes"], coverage)
        tsv(work/"weights.tsv", key_names + ["gene", "weight"], weights)
        tables = ("orthologs.tsv", "membership.tsv", "pathway_coverage.tsv", "weights.tsv")
        as_json(work/"registry.json", {
            "references": references, "orthologs": len(pairs), "original_pathways": len(sets),
            "canonical_id": "human Ensembl release-113 gene stable ID",
            "mapping_rule": "exact human symbol, Ensembl ortholog_one2one, equal weight per retained ortholog",
            "homology_source": ("Compara protein_default and ncrna_default gene trees" if route == "ftp"
                                else "Ensembl Genes BioMart release 113"),
            "coverage": {"minimum_members": 10, "minimum_fraction_of_original": 0.25},
            "eligible_mask": ({"path": str(args.eligible), "sha256": digest(args.eligible)}
                              if args.eligible else None),
            "universe": "discovery-eligible orthologs" if args.eligible else "reference-only, before discovery mask",
            "outputs_sha256": {name: digest(work/name) for name in tables},
        })
        for name in (*tables, "registry.json"):
            (work/name).replace(out/name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    get = sub.add_parser("fetch")
    get.add_argument("--cache", type=Path, required=True)
    get.add_argument("--route", choices=["biomart", "ftp", "martdump"], default="biomart")
    get.add_argument("--timeout", type=int, default=240)
    make = sub.add_parser("build")
    make.add_argument("--cache", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--eligible", type=Path, help="Discovery-only ortholog allow-list TSV")
    args = parser.parse_args()
    (fetch if args.mode == "fetch" else build)(args)


if __name__ == "__main__":
    main()
