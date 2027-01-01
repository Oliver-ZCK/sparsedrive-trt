#!/bin/bash
# =============================================================================
# sparsedrive-trt | Evaluation
# =============================================================================
# Usage:
#   bash scripts/eval.sh                      # detection + tracking (run 1)
#   bash scripts/eval.sh --planning-only      # planning (run 2)
#   bash scripts/eval.sh --mapping-motion-only # mapping + motion (run 3)
#
# The five tasks never fit in one process on 24-27GB RAM machines;
# three separate runs share identical inference but split the evaluation.
# =============================================================================
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV:-sparsedrive}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH

SD_ROOT=${SD_ROOT:-$HOME/projects/SparseDrive}
CKPT=${CKPT:-$SD_ROOT/ckpt/sparsedrive_stage2.pth}
SRC_CONFIG=$SD_ROOT/projects/configs/sparsedrive_small_stage2.py
RUN_CONFIG=$(mktemp /tmp/eval_config_XXXX.py)
trap 'rm -f "$RUN_CONFIG"' EXIT

cd $SD_ROOT
export PYTHONPATH=$SD_ROOT:$PYTHONPATH

# Copy config so the upstream clone is never mutated (crash-safe).
cp "$SRC_CONFIG" "$RUN_CONFIG"

# eval_mode lives after line 700; task_config (model structure) must stay True.
case "$1" in
    --planning-only)
        sed -i '700,$s/with_det=True/with_det=False/; 700,$s/with_tracking=True/with_tracking=False/; 700,$s/with_map=True/with_map=False/; 700,$s/with_motion=True/with_motion=False/' "$RUN_CONFIG"
        ;;
    --mapping-motion-only)
        sed -i '700,$s/with_det=True/with_det=False/; 700,$s/with_tracking=True/with_tracking=False/; 700,$s/with_planning=True/with_planning=False/' "$RUN_CONFIG"
        ;;
    "")
        ;;
    *)
        echo "unknown option: $1" >&2; exit 1
        ;;
esac

python tools/test.py "$RUN_CONFIG" "$CKPT" --eval bbox
