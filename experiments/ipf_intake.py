"""Collect the registered IPF benchmark inputs from GEO into a server-side cache.

Run `python3 experiments/ipf_intake.py plan --root PATH` to print the file
plan without contacting GEO. `metadata` obtains the family SOFT records and
small annotations. `fetch` also obtains the count matrices. Each study owns
a manifest and resumable partial downloads under PATH/<accession>/.
Use --adopt-cache with metadata or fetch to validate and register files already
placed in that directory. Adoption never downloads missing payloads.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import Request, urlopen
import http.client
import zipfile
import zlib


FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"
REGISTRY = {
    "GSE136831": {
        "AllCells.GeneIDs.txt.gz": "metadata",
        "AllCells.cellBarcodes.txt.gz": "metadata",
        "AllCells.Samples.CellType.MetadataTable.txt.gz": "metadata",
        "RawCounts_Sparse.mtx.gz": "counts",
    },
    "GSE135893": {
        "genes.tsv.gz": "metadata",
        "barcodes.tsv.gz": "metadata",
        "IPF_metadata.csv.gz": "metadata",
        "matrix.mtx.gz": "counts",
    },
    "GSE141259": {
        "WholeLung_genes.txt.gz": "metadata",
        "WholeLung_barcodes.txt.gz": "metadata",
        "WholeLung_cellinfo.csv.gz": "metadata",
        "WholeLung_rawcounts.mtx.gz": "counts",
    },
    "GSE234197": {
        "HTOs_assignment.xlsx": "metadata",
        "RAW.tar": "counts",
    },
    "GSE111664": {"RAW.tar": "counts"},
}


def file_plan(series, with_truchi_object=False):
    directory = f"{FTP}/{series[:-3]}nnn/{series}"
    files = {f"{series}_family.soft.gz": ("family", f"{directory}/soft/{series}_family.soft.gz")}
    suffixes = dict(REGISTRY[series])
    if series == "GSE234197" and with_truchi_object:
        suffixes["Truchi_et_al_seuratobj.rds.gz"] = "annotations_object"
    for suffix, role in suffixes.items():
        name = f"{series}_{suffix}"
        files[name] = (role, f"{directory}/suppl/{name}")
    return files


def deposited_urls(soft):
    """Resolve deposited series URLs. GEO's generated RAW tars can be absent from SOFT."""
    urls = {}
    with gzip.open(soft, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("!Series_supplementary_file"):
                continue
            url = urlsplit(line.partition(" = ")[2].strip())
            if url.hostname != "ftp.ncbi.nlm.nih.gov" or url.scheme not in {"ftp", "https", "http"}:
                continue
            urls[Path(unquote(url.path)).name] = urlunsplit(("https", url.netloc, url.path, url.query, ""))
    return urls


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temp.replace(path)


@contextmanager
def study_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".intake.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def digest(path):
    with path.open("rb") as handle:
        return digest_stream(handle)


def digest_stream(handle):
    checksum = hashlib.sha256()
    for block in iter(lambda: handle.read(4 * 1024**2), b""):
        checksum.update(block)
    return checksum.hexdigest()


def check_format(path, name):
    with path.open("rb") as handle:
        header = handle.read(512)
    if not header or header.lstrip().lower().startswith((b"<!doctype html", b"<html")):
        raise ValueError(f"{name}: empty file or web page")
    if name.endswith(".gz") and not header.startswith(b"\x1f\x8b"):
        raise ValueError(f"{name}: missing gzip header")
    if name.endswith(".xlsx") and not header.startswith(b"PK\x03\x04"):
        raise ValueError(f"{name}: missing XLSX archive header")
    if name.endswith(".tar"):
        with tarfile.open(path, "r:") as archive:
            if archive.next() is None:
                raise ValueError(f"{name}: empty tar archive")


def remote_size(url, timeout, attempts):
    """Use GEO's identity-encoded representation, never a local size estimate."""
    headers = {"User-Agent": "scDECODE-IPF-intake/1", "Accept-Encoding": "identity"}
    problems = []
    for attempt in range(attempts):
        for method in ("HEAD", "GET"):
            request_headers = headers if method == "HEAD" else {**headers, "Range": "bytes=0-0"}
            try:
                with urlopen(Request(url, method=method, headers=request_headers), timeout=timeout) as resp:
                    encoding = resp.headers.get("Content-Encoding", "identity").lower()
                    if encoding != "identity":
                        raise ValueError(f"unexpected Content-Encoding {encoding!r}")
                    if method == "HEAD" and resp.status == 200:
                        length = resp.headers.get("Content-Length", "")
                        if length.isdigit() and int(length) > 0:
                            return int(length)
                    if method == "GET" and resp.status == 206:
                        span = re.fullmatch(r"bytes 0-0/(\d+)", resp.headers.get("Content-Range", ""))
                        if span and int(span[1]) > 0 and len(resp.read(2)) == 1:
                            return int(span[1])
                    raise ValueError(f"HTTP {resp.status} without a usable remote length")
            except (OSError, ValueError, http.client.HTTPException) as error:
                problems.append(f"{method} {error}")
        if attempt + 1 < attempts:
            time.sleep(min(2 ** attempt, 8))
    raise ValueError(f"cannot establish GEO size for {url}: {', '.join(problems[-2:])}")


def check_archive(handle, name, size):
    """Read compressed members to EOF and check both end markers of a plain tar."""
    block_size = 4 * 1024**2
    if name.endswith(".gz"):
        if handle.read(2) != b"\x1f\x8b":
            raise ValueError(f"{name}: missing gzip header")
        handle.seek(0)
        with gzip.GzipFile(fileobj=handle) as stream:
            while stream.read(block_size):
                pass
    elif name.endswith(".xlsx"):
        with zipfile.ZipFile(handle) as archive:
            if not {"[Content_Types].xml", "xl/workbook.xml"}.issubset(archive.namelist()):
                raise ValueError(f"{name}: missing workbook structure")
            broken = archive.testzip()
            if broken is not None:
                raise ValueError(f"{name}: corrupt XLSX member {broken}")
    elif name.endswith(".tar"):
        if size % tarfile.BLOCKSIZE:
            raise ValueError(f"{name}: incomplete tar block")
        payload_end = 0
        with tarfile.open(fileobj=handle, mode="r:") as archive:
            for member in archive:
                payload_end = archive.offset
                if member.isfile():
                    with archive.extractfile(member) as data:
                        if member.name.endswith(".gz"):
                            with gzip.GzipFile(fileobj=data) as stream:
                                while stream.read(block_size):
                                    pass
                        else:
                            while data.read(block_size):
                                pass
        if not payload_end or size - payload_end < 2 * tarfile.BLOCKSIZE:
            raise ValueError(f"{name}: missing tar members or terminal blocks")
        handle.seek(payload_end)
        for block in iter(lambda: handle.read(block_size), b""):
            if block.strip(b"\0"):
                raise ValueError(f"{name}: invalid tar end padding or header")
    else:
        raise ValueError(f"{name}: no registered integrity check for this format")


def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def check_idle(path):
    if os.path.lexists(path.with_name(path.name + ".part")):
        raise ValueError(f"{path.name}: partial transfer present, retry after it finishes")


def validate_cache(path, url, entry, args):
    check_idle(path)
    with path.open("rb") as handle:
        initial = os.fstat(handle.fileno())
        if entry.get("sha256") and (entry.get("url") != url or entry.get("bytes") != initial.st_size):
            raise ValueError(f"{path.name}: URL or byte count differs from its registered checksum record")
        if args.adopt_cache:
            expected = remote_size(url, args.timeout, args.attempts)
            if initial.st_size != expected:
                raise ValueError(f"{path.name}: {initial.st_size} cached bytes, GEO reports {expected}")
            check_archive(handle, path.name, expected)
            handle.seek(0)
        checksum = digest_stream(handle)
        if entry.get("sha256") and checksum != entry["sha256"]:
            raise ValueError(f"{path.name}: SHA-256 differs from its registered checksum")
        if identity(initial) != identity(os.fstat(handle.fileno())):
            raise ValueError(f"{path.name}: file changed during validation")
    return initial, checksum


def fetch_file(url, path, timeout, attempts):
    """Resume only with a matching HTTP validator, and publish complete bytes atomically."""
    partial = path.with_name(path.name + ".part")
    sidecar = path.with_name(path.name + ".part.json")
    for attempt in range(attempts):
        try:
            previous = read_json(sidecar)
            offset = partial.stat().st_size if partial.exists() else 0
            validator = previous.get("validator")
            resume = bool(offset and validator and previous.get("url") == url)
            headers = {"User-Agent": "scDECODE-IPF-intake/1", "Accept-Encoding": "identity"}
            if resume:
                headers.update({"Range": f"bytes={offset}-", "If-Range": validator})
            with urlopen(Request(url, headers=headers), timeout=timeout) as response:
                if response.status == 206:
                    span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not resume or not span or int(span[1]) != offset or int(span[2]) != int(span[3]) - 1:
                        raise ValueError(f"{path.name}: invalid partial-content range")
                    total = int(span[3])
                    mode = "ab"
                elif response.status == 200:
                    length = response.headers.get("Content-Length")
                    total = int(length) if length is not None else None
                    mode = "wb"
                else:
                    raise ValueError(f"{path.name}: unexpected HTTP status {response.status}")
                etag = response.headers.get("ETag")
                validator = etag if etag and not etag.startswith("W/") else response.headers.get("Last-Modified")
                with partial.open(mode) as output:
                    write_json(sidecar, {"url": url, "validator": validator, "total": total})
                    for block in iter(lambda: response.read(1024**2), b""):
                        output.write(block)
            if total is not None and partial.stat().st_size != total:
                raise OSError(f"{path.name}: received {partial.stat().st_size} bytes, expected {total}")
            check_format(partial, path.name)
            sha256 = digest(partial)
            partial.replace(path)
            sidecar.unlink(missing_ok=True)
            return sha256
        except (OSError, ValueError, http.client.HTTPException) as error:
            # An interrupted run can leave a complete transfer with no final rename.
            # A server rejecting the offset also needs a fresh request.
            if isinstance(error, ValueError) or isinstance(error, HTTPError) and error.code == 416:
                sidecar.unlink(missing_ok=True)
            if attempt + 1 == attempts:
                raise
            print(f"{path.name}: {error}; retry {attempt + 2}/{attempts}", file=sys.stderr, flush=True)
            time.sleep(min(2 ** attempt, 8))
    raise AssertionError("attempts must be positive")


def acquire(series, args):
    files = file_plan(series, args.with_truchi_object)
    directory = args.root / series
    family = directory / f"{series}_family.soft.gz"
    errors = []
    with study_lock(directory):
        manifest_path = directory / "manifest.json"
        manifest = read_json(manifest_path) or {"series": series, "format_version": 1, "files": {}}
        entries = manifest["files"]
        urls = {}
        for name, (role, canonical) in files.items():
            url = urls.get(name, canonical)
            path = directory / name
            entry = entries.setdefault(name, {"role": role, "status": "planned", "url": url})
            if args.mode == "metadata" and role not in {"metadata", "family"}:
                continue
            try:
                validated = None
                unchanged = (entry.get("status") == "complete" and path.is_file()
                             and entry.get("bytes") == path.stat().st_size
                             and entry.get("mtime_ns") == path.stat().st_mtime_ns
                             and entry.get("sha256") and entry.get("url") == url)
                if args.adopt_cache or (args.verify and entry.get("sha256")):
                    print(f"{series}: validating {name}", flush=True)
                    validated, sha256 = validate_cache(path, url, entry, args)
                elif not unchanged:
                    entry["status"] = "downloading"
                    entry.pop("error", None)
                    write_json(manifest_path, manifest)
                    print(f"{series}: collecting {name}", flush=True)
                    sha256 = fetch_file(url, path, args.timeout, args.attempts)
                if role == "family":
                    urls = deposited_urls(family)
                if validated is not None or not unchanged:
                    info = path.stat()
                    if validated is not None:
                        check_idle(path)
                        if identity(validated) != identity(info):
                            raise ValueError(f"{name}: file changed before registration")
                    entry.update(url=url, status="complete", bytes=info.st_size,
                                 sha256=sha256, mtime_ns=info.st_mtime_ns)
                    entry.pop("error", None)
            except (OSError, ValueError, EOFError, http.client.HTTPException, tarfile.TarError,
                    zipfile.BadZipFile, zlib.error, RuntimeError) as error:
                # Preserve any prior registered checksum so failed verification cannot
                # turn a subsequent verification into an implicit fresh download.
                entry.update(status="failed", error=str(error))
                errors.append(f"{series}/{name}: {error}")
            write_json(manifest_path, manifest)
        write_json(manifest_path, manifest)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "metadata", "fetch"))
    parser.add_argument("--root", required=True, type=Path, help="Server-side download directory")
    parser.add_argument("--series", nargs="+", choices=sorted(REGISTRY), default=list(REGISTRY))
    parser.add_argument("--with-truchi-object", action="store_true",
                        help="Also collect the original 2.3 GB annotated Truchi Seurat object in fetch mode")
    parser.add_argument("--verify", action="store_true", help="Rehash previously completed files before reuse")
    parser.add_argument("--adopt-cache", action="store_true",
                        help="Register completed local files after GEO size and full archive checks. "
                             "Fail on missing files and active .part transfers without downloading payloads.")
    parser.add_argument("--timeout", type=int, default=90, help="Timeout per network read in seconds")
    parser.add_argument("--attempts", type=int, default=3, help="Attempts per file")
    args = parser.parse_args()
    if min(args.timeout, args.attempts) < 1:
        parser.error("--timeout and --attempts must be positive")
    if args.adopt_cache and args.mode == "plan":
        parser.error("--adopt-cache requires metadata or fetch")
    errors = []
    for series in dict.fromkeys(args.series):
        if args.mode == "plan":
            for name, (role, url) in file_plan(series, args.with_truchi_object).items():
                print(f"{role}\t{args.root / series / name}\t{url}")
        else:
            errors.extend(acquire(series, args))
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
