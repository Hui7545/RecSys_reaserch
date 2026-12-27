#!/usr/bin/env bash
# Run the original TIGER trainer against the previous four-GPU reference.
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
reference=../DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42
sid_dir=${1:-outputs/Beauty/seed-42}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
exec "$GRIS_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=4 \
    ../DeSE-SID/train_tiger.py --reference-dir "$reference" --sid-dir "$sid_dir"
