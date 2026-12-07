#!/usr/bin/env bash
# Launch one fixed discovery fit, or one element of an LSF bootstrap array.
set -euo pipefail
root=$(cd -- "$1" && pwd -P)
task=$2
draw=${3:-${LSB_JOBINDEX:-0}}
workers=${4:-1}
[[ $task == primary || $task == panel || $task == smoking ]] || exit 2
[[ $draw =~ ^[0-9]+$ && $workers =~ ^[1-9][0-9]*$ ]] || exit 2
export LC_ALL=C OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$root/src"
python=${IPF_PYTHON:-"$HOME/miniconda3/envs/CMML/bin/python"}
discovery="$root/analysis/discovery"
design="$root/analysis/design"
if [[ $task == smoking ]]; then
    [[ $draw == 0 ]] || exit 2
    task=primary
    design="$root/analysis/design_smoking"
    discovery="$root/analysis/discovery_smoking"
fi
output=$discovery
if (( draw > 0 )); then
    printf -v suffix 'draw-%04d' "$draw"
    output="$discovery/native_stability/$suffix"
fi
mkdir -p "$output"
exec 9>"$output/native-$task.run.lock"
flock 9
name=native
[[ $task != panel ]] || name=native_panel
if [[ -f $output/native-$task.sha256 ]]; then
    (cd "$output"; sha256sum -c "native-$task.sha256")
    exit
fi
"$python" -m experiments.ipf_native "$task" --design "$design" --output "$discovery" \
    --rscript "$root/runtime/bin/Rscript" --library "$root/runtime/R-library" --permutations 99 \
    --workers "$workers" --draw "$draw"
(cd "$output"; sha256sum "$name.tsv" "native_${task}_details/run.json" >"native-$task.sha256.tmp"; mv "native-$task.sha256.tmp" "native-$task.sha256")
