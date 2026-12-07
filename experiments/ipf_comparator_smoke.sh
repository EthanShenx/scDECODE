#!/usr/bin/env bash
# Run both native bridges on the repository's fixed synthetic donor example.
set -euo pipefail
root=$(cd -- "$1" && pwd -P)
rt="$root/runtime"
out="$rt/bridge-smoke"
mkdir -p "$out"
exec 8>"$out/.lock"
flock 8
cd "$root/src"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=${IPF_PYTHON:-"$HOME/miniconda3/envs/CMML/bin/python"}
"$python" -m experiments.benchmark_comparators --rscript "$rt/bin/Rscript" --r-library "$rt/R-library" \
    --output "$out" --seed 42 --donors-per-arm 15 --permutations 19 --native-timeout 1200
"$python" - "$rt" <<'PY'
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scdecode.benchmarks import CAMO_REF, SINGIST_REF

rt = Path(sys.argv[1])
out = rt/"bridge-smoke"
meta = json.loads((out/"comparator_run.json").read_text())
proof = {"native":{}, "case":meta["case"], "seed":meta["seed"], "permutations":meta["native_permutations"]}
for name, commit in (("CAMO", CAMO_REF), ("singIST", SINGIST_REF)):
    installed = json.loads((rt/"comparator-build"/f"{name}.json").read_text())
    run = meta["native"][name]
    if installed["commit"] != commit or run["source_ref"] != commit or run["status"] != "completed":
        raise ValueError(f"{name}: installation or native bridge failed: {run}")
    path = out/f"{name.lower()}_scores.tsv"
    scores = pd.read_csv(path, sep="\t")
    column = "d_score" if name == "CAMO" else "recapitulation"
    key = "target" if name == "CAMO" else "pathway"
    measurements = scores.set_index(key)[column]
    if not all(label in measurements and np.isfinite(measurements[label]) for label in ("opposed","shared")):
        raise ValueError(f"{name}: synthetic shared or opposed pathway lacks a finite native score.")
    record = {"version":installed["version"], "source_commit":commit, "archive_sha256":installed["sha256"],
              "score_sha256":hashlib.sha256(path.read_bytes()).hexdigest(), "scores":{}}
    for label in ("opposed","shared"):
        record["scores"][label] = float(measurements[label])
    proof["native"][name] = record
stage = out/"verified.tmp"
stage.write_text(json.dumps(proof, indent=2) + "\n")
stage.replace(out/"verified.json")
print(json.dumps(proof, indent=2))
PY
