#!/usr/bin/env bash
# One waiting process on the designated server; LSF owns compute and logs.
set -euo pipefail
root=${IPF_ROOT:-"$HOME/scdecode-ipf-benchmark/v1"}
cd "$root"
mkdir -p analysis/status
exec 8>analysis/status/dispatch.flock
flock -n 8 || exit 0
wait_for() { until [[ -s "$1" ]]; do sleep 20; done; }
submit() {
    local stage="$1" cpus="$2" mem="$3" prefix="$root/analysis/status/$1"
    if [[ -s "$prefix.done" ]]; then return; fi
    if [[ -s "$prefix.job" ]]; then
        echo "$stage has a previous dispatch $(cat "$prefix.job")"
        return
    fi
    bsub -J "ipf_$stage" -n "$cpus" -R "span[hosts=1] rusage[mem=$mem]" \
        -o "$root/logs/ipf_$stage.%J.log" "bash $root/src/experiments/ipf_run.sh $stage" | tee "$prefix.job"
}
wait_for analysis/status/discovery.done
submit smoking_prepare 2 2900
wait_for analysis/discovery/native_point_verified.json
wait_for analysis/status/smoking_prepare.done
wait_for analysis/discovery_smoking/native.tsv
submit freeze 3 4500
wait_for analysis/status/freeze.done
wait_for analysis/calibration/summary.json
wait_for analysis/calibration/panel_summary.json
submit replication 3 4500
wait_for analysis/status/replication.done
submit rank 2 2400
submit panel 12 1800
submit split44 2 3400
submit split45 2 3400
submit donor_errors 2 2400
submit aged 2 2400
submit aran 2 2400
submit normalization 2 2400
submit clinical 2 2400
submit aran_common 2 3400
submit smoking 2 2400
