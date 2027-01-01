#!/bin/bash
# =============================================================================
# SparseDrive-TRT | Environment Setup
# =============================================================================
# Tested on: WSL2 Ubuntu (glibc 2.43) + RTX 4070 Ti SUPER (sm_89) + CUDA 11.7
#
# Known pitfalls this script handles (see docs/setup.md for details):
#   1. Ada GPUs (sm_89) need torch cu117 (cu116 wheels lack sm_89 kernels)
#   2. CUDA 11.7 requires g++ <= 11.5 (system g++ 15.x is too new)
#   3. glibc >= 2.28 conflicts with CUDA 11.x math headers (cospi/sinpi/rsqrt)
#   4. cuDNN in WSL2 needs LD_LIBRARY_PATH=/usr/lib/wsl/lib
# =============================================================================
set -e

CONDA_ENV=${CONDA_ENV:-sparsedrive}
SD_ROOT=${SD_ROOT:-$HOME/projects/SparseDrive}

echo "=== [1/7] conda environment: $CONDA_ENV (python 3.8) ==="
source ~/miniconda3/etc/profile.d/conda.sh
conda env list | grep -q "^$CONDA_ENV " || conda create -n $CONDA_ENV python=3.8 -y
conda activate $CONDA_ENV

echo "=== [2/7] PyTorch 1.13.1 + cu117 (sm_89 compatible via PTX JIT) ==="
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117

echo "=== [3/7] mmcv-full 1.7.1 (prebuilt, must match torch/cuda/py/abi) ==="
pip install mmcv-full==1.7.1 \
    -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html

echo "=== [4/7] flash-attn 2.3.2 (prebuilt wheel) + deps ==="
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.3.2/flash_attn-2.3.2+cu117torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl
pip install mmdet==2.28.2 nuscenes-devkit==1.1.10 pyquaternion==0.9.9 \
    motmetrics==1.1.3 pandas==1.1.5 scikit-learn==1.3.0 \
    tensorboard==2.14.0 urllib3==1.26.16 prettytable==3.7.0

echo "=== [5/7] CUDA toolkit 11.7 (nvcc) + g++-11 ==="
conda install -y -c nvidia/label/cuda-11.7.1 --override-channels \
    cuda-nvcc cuda-cudart-dev cuda-libraries-dev
sudo apt-get install -y -qq g++-11 gcc-11

echo "=== [6/7] Patch CUDA math headers (glibc >= 2.28 conflict) ==="
# glibc 2.28+ declares cospi/sinpi/rsqrt with __THROW, conflicting with
# CUDA 11.x __host__ __device__ declarations. The affected kernels in
# deformable_aggregation do not use these functions -> safe to remove.
MATH_H=$CONDA_PREFIX/include/crt/math_functions.h
if grep -q "extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi" "$MATH_H"; then
    sed -i \
      -e 's/^extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x);/\/\/ patched: glibc conflict (unused by deformable_aggregation)/' \
      -e 's/^extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sinpi(double x);/\/\/ patched: glibc conflict/' \
      -e 's/^extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 rsqrt(double x);/\/\/ patched: glibc conflict/' \
      -e 's/^extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  cospif(float x);/\/\/ patched: glibc conflict/' \
      -e 's/^extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  sinpif(float x);/\/\/ patched: glibc conflict/' \
      -e 's/^extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  rsqrtf(float x);/\/\/ patched: glibc conflict/' \
      "$MATH_H"
    echo "  patched $MATH_H"
else
    echo "  already patched"
fi

echo "=== [7/7] Compile deformable_aggregation CUDA op ==="
cd $SD_ROOT/projects/mmdet3d_plugin/ops
CUDA_HOME=$CONDA_PREFIX CC=gcc-11 CXX=g++-11 CUDAHOSTCXX=g++-11 \
    python setup.py develop

echo ""
echo "=== Environment ready. Verify with: ==="
echo "  python scripts/verify_env.py"
