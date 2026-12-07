"""Stage and install the registered native comparators under a private Posit R 4.4.0."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

CRAN = "https://packagemanager.posit.co/cran/__linux__/centos7/2025-10-15/src/contrib"
BIOC = "https://bioconductor.org/packages/3.20"
REPOS = {"cran": CRAN, "bioc": BIOC + "/bioc/src/contrib",
         "annotation": BIOC + "/data/annotation/src/contrib", "experiment": BIOC + "/data/experiment/src/contrib"}
GIT = {"CAMO": ("CAMO-R/Rpackage", "05eccd5a1caf08ca580fdaabe7a897c2e04c9ba4"),
       "singIST": ("DataScienceRD-Almirall/singIST", "bcd4e345fa7bc274ecf1ae5d2d26eb43dbe3dbe3")}
USER_AGENT = "R (4.4.0 x86_64-pc-linux-gnu x86_64 linux-gnu)"


def download(url, path):
    if path.is_file():
        return
    part = path.with_name(path.name + ".part")
    subprocess.run(["curl", "-fLsS", "--connect-timeout", "30", "--max-time", "3600",
                    "--speed-limit", "128", "--speed-time", "180", "--retry", "3",
                    "--user-agent", USER_AGENT, "--output", str(part), url], check=True)
    part.replace(path)


def dcf(value):
    records = []
    record = {}
    key = ""
    for line in value.splitlines() + [""]:
        if not line.strip():
            if record:
                records.append(record)
                record = {}
        elif line[0].isspace():
            record[key] += " " + line.strip()
        else:
            key, _, val = line.partition(":")
            record[key] = val.strip()
    return records


def dependencies(desc):
    return {spec.split("(", 1)[0].strip() for column in ("Depends", "Imports", "LinkingTo")
            for spec in desc.get(column, "").split(",") if spec.strip()}


def hash_file(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def write(path, record):
    part = path.with_name(path.name + ".tmp")
    part.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    part.replace(path)


def contents(path):
    """Read only the package-level DESCRIPTION from an otherwise validated archive."""
    with tarfile.open(path, "r|gz") as arc:
        for member in arc:
            if member.isfile() and member.name.count("/") == 1 and member.name.endswith("/DESCRIPTION"):
                return dcf(arc.extractfile(member).read().decode("utf8"))[0]
    raise ValueError(f"{path}: no package DESCRIPTION")


def upstream(name, directory):
    repo, commit = GIT[name]
    tree_path = directory / f"{name}-{commit}.tree.json"
    download(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1", tree_path)
    tree = json.loads(tree_path.read_text())
    if tree["sha"] != commit or tree["truncated"]:
        raise ValueError(f"{name}: incomplete upstream Git tree")
    path = directory / f"{name}-{commit}.tar.gz"
    download(f"https://codeload.github.com/{repo}/tar.gz/{commit}", path)
    seen = set()
    blobs = {e["path"]: e for e in tree["tree"] if e["type"] == "blob"}
    with tarfile.open(path, "r|gz") as arc:
        for member in arc:
            if not member.isfile():
                continue
            relative = member.name.split("/", 1)[1]
            entry = blobs[relative]
            hashed = hashlib.sha1(f"blob {member.size}\0".encode())
            with arc.extractfile(member) as stream:
                for block in iter(lambda: stream.read(1024**2), b""):
                    hashed.update(block)
            if relative in seen or member.size != entry["size"] or hashed.hexdigest() != entry["sha"]:
                raise ValueError(f"{name}: Git blob mismatch for {relative}")
            seen.add(relative)
    if seen != set(blobs):
        raise ValueError(f"{name}: archive omits upstream Git blobs: {sorted(set(blobs)-seen)}")
    return {"path": str(path), "commit": commit, "sha256": hash_file(path), "description": contents(path)}


def index(name, directory):
    path = directory / f"index-{name}.gz"
    download(REPOS[name] + "/PACKAGES.gz", path)
    with gzip.open(path, "rt") as stream:
        return {desc["Package"]: (name, desc) for desc in dcf(stream.read())}


def graph(runtime, directories, records):
    catalog = {}
    for name in REPOS:
        catalog.update(index(name, directories))
    for name, record in records.items():
        catalog[name] = ("github", record["description"])
    core = {"R"}
    base_dir = runtime / "posit-r44/opt/R/4.4.0/lib/R/library"
    for path in base_dir.glob("*/DESCRIPTION"):
        desc = dcf(path.read_text(encoding="utf8", errors="replace"))[0]
        if desc.get("Priority") == "base":
            core.add(desc["Package"])
    current = list(records)
    jobs = {}
    while current:
        name = current.pop()
        if name in core or name in jobs:
            continue
        origin, desc = catalog[name]
        deps = sorted(dependencies(desc) - core)
        jobs[name] = {"origin": origin, "version": desc["Version"], "dependencies": deps}
        if origin == "github":
            jobs[name].update({k: v for k, v in records[name].items() if k != "description"})
        else:
            filename = f'{name}_{desc["Version"]}.tar.gz'
            jobs[name].update(url=REPOS[origin] + "/" + filename, path=str(directories / filename),
                              source_md5=desc.get("MD5sum"))
        current.extend(deps)
    return jobs


def fetch_package(name, spec):
    path = Path(spec["path"])
    if spec["origin"] != "github":
        download(spec["url"], path)
        if spec["source_md5"] and hash_file(path, "md5") != spec["source_md5"]:
            raise ValueError(f"{name}: repository MD5 mismatch")
        desc = contents(path)
        if desc["Package"] != name or desc["Version"] != spec["version"]:
            raise ValueError(f"{name}: unexpected archive identity")
        if "Built" in desc and not desc["Built"].startswith("R 4.4."):
            raise ValueError(f"{name}: binary built for incompatible R: {desc['Built']}")
        spec["sha256"] = hash_file(path)
        spec["built"] = desc.get("Built")
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    runtime = args.root.resolve() / "runtime"
    directory = runtime / "comparator-sources"
    directory.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        upstream_tasks = {key: pool.submit(upstream, key, directory) for key in GIT}
        records = {key: task.result() for key, task in upstream_tasks.items()}
        jobs = graph(runtime, directory, records)
        write(directory / "dependency-plan.json", jobs)
        print(f"{len(jobs)} registered packages", flush=True)
        pending = {pool.submit(fetch_package, name, spec): name for name, spec in jobs.items() if name not in GIT}
        failed = []
        for idx, future in enumerate(as_completed(pending), 1):
            name = pending[future]
            try:
                jobs[name] = future.result()
                print(f"{idx}/{len(jobs)} {name} ready", flush=True)
            except Exception as exc:
                failed.append(name)
                print(f"{name}: {exc}", flush=True)
        write(directory / "dependency-cache.json", jobs)
        if failed:
            raise SystemExit(f"Failed downloads: {', '.join(failed)}")


if __name__ == "__main__":
    main()
