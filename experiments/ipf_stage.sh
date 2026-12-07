#!/usr/bin/env bash
# On the login node: nohup bash ipf_stage.sh ROOT SERIES >stage.log 2>&1 &
# IPF_QUEUE, IPF_WALLTIME, IPF_MEMORY_MB and IPF_PYTHON may be set by the caller.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash ipf_stage.sh ROOT SERIES [--qc-worker]" >&2
    exit 2
fi
root=$(cd -- "$1" && pwd -P)
series=$2
worker=${3:-}
[[ -z $worker || $worker == --qc-worker ]] || exit 2
case "$series" in
    GSE136831|GSE135893|GSE141259|GSE234197|GSE111664) ;;
    *) echo "Unregistered series: $series" >&2; exit 2 ;;
esac
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
script="$scripts/ipf_stage.sh"
python=${IPF_PYTHON:-"$HOME/miniconda3/envs/CMML/bin/python"}
cache=${IPF_INTAKE:-"$root/intake"}
cells=${IPF_CELLS:-"$root/qc/cells"}
derived=${IPF_DERIVED:-"$root/derived"}
truchi=${IPF_TRUCHI:-"$root/qc/truchi"}
state="$root/qc/stages/$series"
mkdir -p -- "$state" "$cache/$series"
exec 9>"$state/stage.lock"
flock 9
die() { echo "$series: $*" >&2; exit 1; }
[[ -x $python ]] || die "Python interpreter is unavailable: $python"

# A receipt binds the publisher-file manifest to the stat identity of every
# input and the exact audited cell assignments. QC delivery also hashes its outputs.
receipt() {
    "$python" - "$1" "$scripts" "$cache" "$cells" "$derived" "$truchi" "$state" "$series" <<'PY'
import hashlib
import json
from pathlib import Path
import re
import sys

action, scripts, cache, cells, derived, truchi, state, series = sys.argv[1:]
sys.path.insert(0, scripts)
from ipf_intake import file_plan

cache, cells, derived, truchi, state = map(Path, (cache, cells, derived, truchi, state))
def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()

def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    temp.replace(path)

def run():
    source = {}
    directory = cache / series
    manifest = json.loads((directory / "manifest.json").read_text())
    for name in file_plan(series):
        entry = manifest["files"][name]
        info = (directory / name).stat()
        if ((directory / (name + ".part")).exists() or entry["status"] != "complete"
                or not re.fullmatch("[0-9a-f]{64}", entry["sha256"] or "")
                or [info.st_size, info.st_mtime_ns] != [entry["bytes"], entry["mtime_ns"]]):
            raise ValueError(f"unverified or modified input {name}")
        source[name] = [entry["sha256"], info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    source_file = state / "sources.json"
    if action == "record-sources":
        write(source_file, source)
        return
    if json.loads(source_file.read_text()) != source:
        raise ValueError("source receipt differs from current intake")
    if action == "check-sources":
        return
    if series == "GSE234197":
        inputs = {"qc_script": fingerprint(Path(scripts) / "ipf_truchi.py")}
        outputs = [truchi / name for name in ("audit.json", "donor_support.tsv", "cell_tags.tsv.gz")]
    elif series == "GSE111664":
        inputs, outputs = {}, []
    else:
        inputs = {name: fingerprint(cells / series / name) for name in ("audit.json", "cell_assignments.tsv.gz")}
        inputs["qc_script"] = fingerprint(Path(scripts) / "ipf_pseudobulk.py")
        outputs = [derived / series / name for name in ("audit.json", "profiles.tsv", "features.tsv", "counts.npz")]
    record = {"series": series, "stage": "blinded QC" if outputs else "registered intake",
              "sources": source, "qc_inputs": inputs,
              "outputs_sha256": {str(path): fingerprint(path) for path in outputs}}
    complete = state / "complete.json"
    if action == "finish":
        write(complete, record)
    elif action != "check-complete" or record != json.loads(complete.read_text()):
        raise ValueError("completed QC receipt differs")

try:
    run()
except (OSError, KeyError, TypeError, ValueError) as err:
    sys.exit(str(err))
PY
}

run_qc() {
    receipt check-sources
    if [[ -f $state/complete.json ]] && receipt check-complete; then
        echo "$series: verified existing checkpoint $state/complete.json"
        return
    fi
    case "$series" in
        GSE234197)
            "$python" "$scripts/ipf_truchi.py" --archive "$cache/$series/${series}_RAW.tar" \
                --tag-map "$cache/$series/${series}_HTOs_assignment.xlsx" --out-dir "$truchi" ;;
        GSE111664) ;;  # Registered reserve. No analysis of the reserve cohort.
        *)
            [[ -s $cells/$series/audit.json && -s $cells/$series/cell_assignments.tsv.gz ]] ||
                die "Missing blinded cell assignments under $cells/$series"
            "$python" "$scripts/ipf_pseudobulk.py" --root "$cache" --audit "$cells" \
                --output "$derived" --series "$series" ;;
    esac
    receipt finish
    echo "$series: completed $state/complete.json"
}
if [[ $worker == --qc-worker ]]; then run_qc; exit; fi
if [[ -f $state/complete.json ]] && receipt check-complete; then
    echo "$series: verified existing checkpoint $state/complete.json"
    exit 0
fi

fuser=$(command -v fuser || true)
[[ -n $fuser ]] || { [[ ! -x /sbin/fuser ]] || fuser=/sbin/fuser; }
[[ -n $fuser ]] || { [[ ! -x /usr/sbin/fuser ]] || fuser=/usr/sbin/fuser; }
[[ -x $fuser ]] || die "fuser is required to coordinate externally owned partial transfers"

busy() {
    local part=$1
    if [[ -e $part ]] && "$fuser" -s "$part"; then return 0; fi
    # curl can close the file between retries. Also recognize the exact output
    # argument in a native curl process owned by this user on this host.
    "$python" - "$part" <<'PY'
import os, sys
from pathlib import Path
target = os.fsencode(os.path.realpath(sys.argv[1]))
for proc in Path("/proc").glob("[0-9]*"):
    try:
        if proc.stat().st_uid != os.getuid() or (proc / "comm").read_bytes().strip() != b"curl":
            continue
        argv = (proc / "cmdline").read_bytes().split(b"\0")
        for i, arg in enumerate(argv):
            if arg in (b"-o", b"--output") and i + 1 < len(argv):
                value = argv[i+1]
            elif arg.startswith(b"--output="):
                value = arg.partition(b"=")[2]
            elif arg.startswith(b"-o") and len(arg) > 2:
                value = arg[2:]
            else:
                continue
            if os.path.realpath(os.path.join(os.fsencode((proc / "cwd").resolve()), value)) == target:
                sys.exit(0)
    except (OSError, RuntimeError):
        continue
sys.exit(1)
PY
}

wait_idle() {
    local part=$1 start=$SECONDS wait_max=${IPF_WRITER_WAIT_SECONDS:-43200}
    local quiet=0 previous="" current
    while :; do
        if busy "$part"; then quiet=0
        elif [[ ! -e $part ]]; then return
        else
            current=$(stat -Lc '%d:%i:%s:%y:%z' -- "$part") || continue
            if [[ $current == "$previous" ]]; then quiet=$((quiet + 1)); else quiet=0; fi
            previous=$current
            if (( quiet >= 2 )); then return; fi
        fi
        (( SECONDS - start < wait_max )) || die "native writer still owns $part; rerun after completion"
        sleep "${IPF_WRITER_POLL_SECONDS:-15}"
    done
}

collect() {
    local target=$1 url=$2 native="$1.part" private="$1.stage.part" backup expected size attempt
    wait_idle "$native"
    if [[ -e $native ]]; then
        # Keep original bytes on this filesystem. A transfer started afterwards
        # can create a new native .part independently of the stage-owned curl.
        [[ -z ${LSB_JOBID:-} ]] ||
            die "native partial present at $native; resume collection on its login host"
        backup=$(mktemp -d -- "${target%/*}/.stage-orphan.XXXXXXXX")
        if busy "$native"; then die "native transfer restarted for $target; rerun"; fi
        mv -- "$native" "$backup/"
        echo "$series: preserved $native under $backup"
        if [[ ! -f $target ]] && { [[ ! -f $private ]] || [[ $(stat -c %s -- "$backup/${native##*/}") -gt $(stat -c %s -- "$private") ]]; }; then
            cp --reflink=auto -- "$backup/${native##*/}" "$private.copy"
            mv -- "$private.copy" "$private"
        fi
    fi
    [[ ! -f $target ]] || return 0
    expected=$("$python" - "$scripts" "$url" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from ipf_intake import remote_size
print(remote_size(sys.argv[2], 90, 3))
PY
)
    for ((attempt=1; attempt<=${IPF_CURL_ATTEMPTS:-8}; attempt++)); do
        size=0
        [[ ! -f $private ]] || size=$(stat -c %s -- "$private")
        (( size <= expected )) || die "partial exceeds GEO length: $private ($size > $expected)"
        if (( size == expected )); then break; fi
        echo "$series: transfer ${target##*/} at $size/$expected bytes (attempt $attempt)"
        if curl --fail --silent --show-error --location --continue-at - --connect-timeout 30 \
            --speed-time 180 --speed-limit 1024 --max-time "${IPF_CURL_MAX_SECONDS:-3600}" \
            --output "$private" "$url"; then break; fi
        if (( attempt < ${IPF_CURL_ATTEMPTS:-8} )); then sleep 10; fi
    done
    [[ -f $private && $(stat -c %s -- "$private") -eq $expected ]] ||
        die "incomplete transfer retained at $private"
    wait_idle "$native"
    [[ ! -e $native ]] || die "a new native partial appeared at $native; rerun after it settles"
    # Atomic no-replacement publish even if an external process completed first.
    if ln -- "$private" "$target"; then
        unlink "$private"
    else
        [[ -f $target ]] || die "cannot publish $target"
    fi
}

if [[ ! -f $state/sources.json ]] || ! receipt check-sources; then
    "$python" "$scripts/ipf_intake.py" plan --root "$cache" --series "$series" >"$state/plan.tsv"
    while IFS=$'\t' read -r role target url; do
        collect "$target" "$url"
    done <"$state/plan.tsv"
    "$python" "$scripts/ipf_intake.py" fetch --root "$cache" --series "$series" --adopt-cache
    receipt record-sources
fi
if [[ -n ${LSB_JOBID:-} || $series == GSE111664 ]]; then run_qc; exit; fi

command -v bsub >/dev/null || die "LSF bsub unavailable; inputs are checkpointed"
command -v bjobs >/dev/null || die "LSF bjobs unavailable; inputs are checkpointed"
run_id=$(printf '%s' "$root" | cksum | cut -d' ' -f1)
job_name="ipf_qc_${series}_${run_id}"
if [[ -s $state/job.id ]]; then
    old=$(<"$state/job.id")
    if status=$(bjobs -noheader -o stat "$old" 2>&1); then
        case "${status//[[:space:]]/}" in
            DONE|EXIT) ;;
            *) echo "$series: existing LSF job $old ($status)"; exit 0 ;;
        esac
    elif [[ $status != *"not found"* && $status != *"not exist"* ]]; then
        die "cannot check prior LSF job $old: $status"
    fi
fi
# Recover a submission interrupted after LSF accepted it and before job.id was saved.
if found=$(bjobs -noheader -J "$job_name" -o 'jobid stat' 2>&1); then
    while read -r job status; do
        [[ $job =~ ^[0-9]+$ ]] || continue
        case "$status" in DONE|EXIT) continue ;; esac
        printf '%s\n' "$job" >"$state/job.id"
        echo "$series: recovered LSF job $job ($status)"
        exit 0
    done <<<"$found"
elif [[ $found != *"not found"* && $found != *"not exist"* && $found != *"job found"* ]]; then
    die "cannot look up LSF job $job_name: $found"
fi
opts=(-J "$job_name" -n 1 -W "${IPF_WALLTIME:-4:00}" -R "rusage[mem=${IPF_MEMORY_MB:-8000}]"
      -o "$state/qc.%J.out" -e "$state/qc.%J.err")
[[ -z ${IPF_QUEUE:-} ]] || opts+=(-q "$IPF_QUEUE")
result=$(bsub "${opts[@]}" bash "$script" "$root" "$series" --qc-worker 9>&-)
echo "$result"
job_pattern='Job[[:space:]]*<([0-9]+)>'
if [[ $result =~ $job_pattern ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}" >"$state/job.id.tmp"
    mv -- "$state/job.id.tmp" "$state/job.id"
else
    die "LSF returned an unrecognized job ID: $result"
fi
