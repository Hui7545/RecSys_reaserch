#!/usr/bin/env bash
# Run the same four-rank Beauty TIGER trainer used by balanced_k3.
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
reference=../DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42
trial=${1:?Supply a Swing codebook directory}
sid_dir=$trial
if [[ -f "$trial/tiger_input/Beauty.sem_ids" ]]; then
    sid_dir="$trial/tiger_input"
fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
exec "$GRIS_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=4 \
    ../DeSE-SID/train_tiger.py --reference-dir "$reference" --sid-dir "$sid_dir" \
    --output-dir "$trial/tiger/seed-42"
