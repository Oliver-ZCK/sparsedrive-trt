#!/bin/bash
# =============================================================================
# SparseDrive-TRT | Data Preparation (full trainval)
# =============================================================================
# Prerequisites (see scripts/download_data.sh):
#   ~/data/nuscenes_download/ contains:
#     v1.0-mini.tgz, v1.0-trainval_meta.tgz, can_bus.zip,
#     v1.0-trainval01..10_blobs.tgz
#   ~/data/nuscenes/maps/expansion/ contains map expansion v1.3 JSONs
#
# Disk strategy: only val-scene sensor files are extracted from blobs
# (~15 GB instead of ~350 GB). Train sensor data is not needed since we
# deploy the official checkpoint (no training).
# =============================================================================
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV:-sparsedrive}

SD_ROOT=${SD_ROOT:-$HOME/projects/SparseDrive}
NUSCENES=${NUSCENES:-$HOME/data/nuscenes}
DL_DIR=${DL_DIR:-$HOME/data/nuscenes_download}

cd $SD_ROOT
export PYTHONPATH=$SD_ROOT:$PYTHONPATH

echo "=== [1/6] Apply compatibility patches to SparseDrive ==="
git apply --check ~/projects/sparsedrive-trt/patches/0001-sparsedrive-compat-patches.patch 2>/dev/null \
  && git apply ~/projects/sparsedrive-trt/patches/0001-sparsedrive-compat-patches.patch \
  && echo "  applied" || echo "  already applied"

echo "=== [2/6] Extract metadata + mini + CAN bus ==="
cd $NUSCENES
[ -d v1.0-trainval ] || tar -xzf $DL_DIR/v1.0-trainval_meta.tgz
[ -d v1.0-mini ]     || tar -xzf $DL_DIR/v1.0-mini.tgz
[ -d can_bus ]       || unzip -o -q $DL_DIR/can_bus.zip
echo "  done"

echo "=== [3/6] Symlink dataset into SparseDrive ==="
mkdir -p $SD_ROOT/data
ln -sfn $NUSCENES $SD_ROOT/data/nuscenes

echo "=== [4/6] Convert full trainval metadata -> info pkl (28130 train / 6019 val) ==="
cd $SD_ROOT
python tools/data_converter/nuscenes_converter.py nuscenes \
    --root-path ./data/nuscenes \
    --canbus ./data/nuscenes \
    --out-dir ./data/infos/ \
    --extra-tag nuscenes \
    --version v1.0 || true   # exits non-zero on missing v1.0-test (expected)

echo "=== [5/6] Generate kmeans anchors from full training set ==="
for s in kmeans_det kmeans_map kmeans_motion kmeans_plan; do
    python tools/kmeans/$s.py 2>&1 | tail -1
done

echo "=== [6/6] Selectively extract val-scene sensor files ==="
python3 - <<'EOF'
import pickle
with open("data/infos/nuscenes_infos_val.pkl", "rb") as f:
    d = pickle.load(f)
files = set()
for info in d["infos"]:
    for cam in info["cams"].values():
        files.add(cam["data_path"].split("nuscenes/")[-1])
    files.add(info["lidar_path"].split("nuscenes/")[-1])
with open("/tmp/val_files.txt", "w") as f:
    f.write("\n".join(sorted(files)))
print(f"  {len(files)} files to extract")
EOF
cd $NUSCENES
for i in 01 02 03 04 05 06 07 08 09 10; do
    tar -xzf $DL_DIR/v1.0-trainval${i}_blobs.tgz -T /tmp/val_files.txt 2>/dev/null || true
    echo "  blob $i done"
done

echo ""
echo "=== Data ready. Counts: ==="
echo "  train: $(python3 -c "import pickle; print(len(pickle.load(open('$SD_ROOT/data/infos/nuscenes_infos_train.pkl','rb'))['infos']))")"
echo "  val:   $(python3 -c "import pickle; print(len(pickle.load(open('$SD_ROOT/data/infos/nuscenes_infos_val.pkl','rb'))['infos']))")"
