#!/usr/bin/env bash
set -euo pipefail
np2_v2_training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
np2_v2_root="$np2_v2_training_dir"
while [[ ! -d "$np2_v2_root/ompl/pdt" || ! -d "$np2_v2_root/ddpg_training" ]]; do
  [[ "$np2_v2_root" != / ]] || { printf 'Cannot locate ws_fuzzy workspace\n' >&2; exit 1; }
  np2_v2_root="$(dirname -- "$np2_v2_root")"
done
cd "$np2_v2_root"
export PYTHONPATH="$np2_v2_root/paper_training/.deps:$(dirname -- "$np2_v2_training_dir"):$np2_v2_root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python3 "$np2_v2_training_dir/v2/train.py" "$@"
