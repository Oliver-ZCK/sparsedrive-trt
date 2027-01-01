#!/bin/bash
# =============================================================================
# SparseDrive-TRT | Dataset Download (nuScenes v1.0 trainval, ~298 GB)
# =============================================================================
# Direct CloudFront links (no login required). aria2c multi-connection.
# Downloads: mini (4G) + meta (0.5G) + CAN bus (0.8G) + 10 blobs (~290G)
# =============================================================================
set -e
DL_DIR=${DL_DIR:-$HOME/data/nuscenes_download}
BASE_URL="https://d36yt3mvayqw5m.cloudfront.net/public/v1.0"
mkdir -p $DL_DIR
command -v aria2c >/dev/null || sudo apt-get install -y aria2

download() {
    aria2c -x16 -s16 -c --file-allocation=none --max-tries=0 --retry-wait=10 \
        -d $DL_DIR -o "$1" "$BASE_URL/$1"
}

download v1.0-mini.tgz
download v1.0-trainval_meta.tgz
download can_bus.zip
for i in 01 02 03 04 05 06 07 08 09 10; do
    download v1.0-trainval${i}_blobs.tgz
done

echo ""
echo "=== Download complete. Map expansion (v1.3) must be downloaded ==="
echo "=== manually from https://www.nuscenes.org/download and extracted  ==="
echo "=== to ~/data/nuscenes/maps/expansion/                                ==="
