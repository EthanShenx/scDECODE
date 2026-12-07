#!/usr/bin/env bash
# Use as an execution copy in ROOT/src. Schedule real analyses on compute nodes.
set -euo pipefail
root=${IPF_ROOT:-"$HOME/scdecode-ipf-benchmark/v1"}
py=${IPF_PYTHON:-"$HOME/miniconda3/envs/CMML/bin/python"}
stage=${1:?choose discovery, freeze, replication, rank, panel, split44, split45 or donor_errors}
cd "$root/src"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export IPF_ALIQUOT_CACHE="$root/analysis/aliquots"
design="$root/analysis/design"
discovery="$root/analysis/discovery"
replication="$root/analysis/replication"
results="$root/analysis/results"
mkdir -p "$root/analysis/status" "$discovery" "$results"
exec 7>"$root/analysis/status/$stage.flock"
flock -n 7 || { echo "$stage is already active"; exit 1; }
stamp="$root/analysis/status/$stage.done"
if [[ -s "$stamp" ]]; then cat "$stamp"; exit 0; fi
echo "$(date -Is) $stage starting"
need() { for f in "$@"; do [[ -s "$f" ]] || { echo "Missing input $f" >&2; return 1; }; done; }
case "$stage" in
  discovery)
    need "$root/intake/GSE136831/GSE136831_RawCounts_Sparse.mtx.gz"
    "$py" -u -m experiments.ipf_cells "$root" GSE136831
    if [[ ! -s "$design/design.lock.json" ]]; then
        "$py" -u -m experiments.ipf_design "$root" design
    fi
    "$py" -u -m experiments.ipf_design "$root" discovery
    ;;
  smoking_prepare)
    need "$root/analysis/status/discovery.done"
    "$py" -m experiments.ipf_smoking "$root"
    ;;
  freeze)
    need "$root/analysis/status/discovery.done" "$discovery/native.tsv" "$discovery/native_panel.tsv" "$discovery/native_point_verified.json"
    "$py" -m experiments.ipf_rankings score --universe "$design/universe.tsv" --effects "$discovery/effects.tsv" \
       --weights "$design/weights.tsv" --native "$discovery/native.tsv" --output "$discovery/scores.tsv"
    "$py" -c 'import pandas as pd,sys; s=pd.read_table(sys.argv[1]); s[s.method.eq("scDECODE") & s.score.notna()].sort_values(["score","cell_type","pathway"],ascending=[False,True,True]).head(3).to_csv(sys.argv[2],sep="\t",index=False)' "$discovery/scores.tsv" "$discovery/three_nominations.tsv"
    if [[ ! -s "$discovery/panel_lock.json" ]]; then
        "$py" -m experiments.ipf_panels freeze --discovery "$discovery/panels.h5ad" --roles "$design/roles.json" \
          --members "$design/candidate_members.tsv" --effects "$discovery/candidate_effects.tsv" --native "$discovery/native_panel.tsv" --output "$discovery/panel_lock.json"
    fi
    if [[ ! -s "$discovery/ridge_coefficients.npz" ]]; then
        "$py" -m experiments.ipf_decoders --discovery "$discovery/panels.h5ad" --lock "$discovery/panel_lock.json" --archive "$discovery/ridge_coefficients.npz"
    fi
    smoke="$root/analysis/discovery_smoking"
    need "$smoke/native.tsv" "$smoke/effects.tsv"
    "$py" -m experiments.ipf_rankings score --universe "$design/universe.tsv" --weights "$design/weights.tsv" --effects "$smoke/effects.tsv" --native "$smoke/native.tsv" --output "$smoke/smoking_scores.tsv"
    tar -czf "$discovery/analysis-source.tar.gz" --exclude="*/__pycache__" scdecode experiments/panel_selection.py experiments/ipf_*.py experiments/ipf_*.sh experiments/ipf_*.R experiments/ipf_orthogonal_registry.json
    "$py" -m pip freeze > "$discovery/python-environment.txt"
    sha256sum "$smoke/smoking_scores.tsv" "$discovery"/{scores.tsv,three_nominations.tsv,panel_lock.json,ridge_coefficients.npz,analysis-source.tar.gz,python-environment.txt} > "$discovery/prediction-lock.sha256"
    ;;
  replication)
    need "$root/analysis/status/freeze.done" "$root/analysis/calibration/summary.json" "$root/analysis/calibration/panel_summary.json"
    sha256sum -c "$discovery/prediction-lock.sha256"
    "$py" -u -m experiments.ipf_design "$root" replication
    ;;
  rank)
    need "$root/analysis/status/replication.done"
    "$py" -m experiments.ipf_rankings evaluate --universe "$design/replication_universe.tsv" --scores "$discovery/scores.tsv" \
      --donors "$replication/external_pathways.tsv" --human-covariates collection_site --output "$results/rankings"
    ;;
  panel|split44|split45)
    need "$root/analysis/status/replication.done"
    seed=43
    draws=2000
    dest=panels
    if [[ "$stage" != panel ]]; then seed="${stage#split}"; draws=0; dest="panels_split_$seed"; fi
    "$py" -m experiments.ipf_panels evaluate --discovery "$discovery/panels.h5ad" --lock "$discovery/panel_lock.json" \
        --test "$replication/panels.h5ad" --test-split-seed "$seed" --draws "$draws" --workers "${LSB_DJOB_NUMPROC:-1}" --output "$results/$dest"
    ;;
  aged|aran|aran_common|normalization|clinical|smoking)
    need "$root/analysis/status/replication.done"
    "$py" -m experiments.ipf_sensitivity "$root" "$stage"
    ;;
  donor_errors)
    need "$root/analysis/status/replication.done"
    "$py" -m experiments.ipf_decoders --discovery "$discovery/panels.h5ad" --lock "$discovery/panel_lock.json" --archive "$discovery/ridge_coefficients.npz" \
       --test "$replication/panels.h5ad" --output "$results/panel_donor_errors.tsv"
    ;;
  *) exit 2 ;;
esac
date -Is > "$stamp.tmp"
mv "$stamp.tmp" "$stamp"
echo "$(date -Is) $stage completed"
