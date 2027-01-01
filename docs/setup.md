# 环境搭建记录

目标：在 WSL2 + RTX 4070 Ti SUPER（sm_89）上运行 SparseDrive 上游环境。
`scripts/setup_env.sh` 为自动化版本，本文记录非显而易见的约束。

## 版本矩阵

| 组件 | 版本 | 约束 |
|---|---|---|
| Python | 3.8 | 上游要求 |
| PyTorch | 1.13.1+cu117 | 见问题 1 |
| mmcv-full | 1.7.1 | 预编译 wheel 须匹配 torch × CUDA × Python × CXX ABI |
| flash-attn | 2.3.2 | 预编译 wheel（源码编译需 20 分钟以上） |
| nvcc | 11.7 | 须与 torch 的 CUDA 版本一致 |
| g++ | 11.5 | 见问题 2 |
| onnx | 1.13.1 | ONNX 导出；配合 torch 1.13.1 / opset 17 |
| onnxruntime | 1.15.1 | CPU 推理验证；见问题 5 |
| patchelf | 0.18+ | 修复 onnxruntime / TensorRT 动态库的 executable stack；见问题 5、6 |
| TensorRT | 8.6.1 | ONNX 解析、engine 构建与 plugin；见问题 6、7 |

## 兼容性问题与解决

### 1. Ada GPU（sm_89）与 CUDA 11.6

上游指定 `torch 1.13.0+cu116`，其预编译 kernel 不含 sm_89（Ada 自 CUDA 11.8 起原生支持）。
解决：改用 `torch 1.13.1+cu117`，其 PTX 可在 sm_89 上 JIT 编译。首次 CUDA 调用有 JIT 延迟，属预期。

### 2. 系统 g++ 过新

CUDA 11.7 的 nvcc 要求 g++ <= 11.5，当前 Ubuntu 自带 g++ 15.x。
解决：`apt install g++-11`，编译时指定 `-ccbin gcc-11`。

### 3. glibc >= 2.28 与 CUDA 11.x 数学头文件冲突

现象：编译任意 .cu 文件报
`exception specification is incompatible with that of previous function "cospi"`。

根因：glibc 2.28+ 对 `cospi/sinpi/rsqrt` 的声明带 `__THROW`（C++ 下为空异常规范），
而 CUDA 11.x 的 `math_functions.h` 将同名函数声明为 `__host__ __device__` 且无异常规范。
nvcc 的 cudafe 前端将两者放入同一符号表，判定冲突。

已尝试：diag_suppress 错误抑制码（无效）、升级 CUDA 11.8（同样失败）、
旧 glibc sysroot（头文件修复但与 conda libstdc++ 链接失败）。

解决：检查 `deformable_aggregation` 源码，其内核未使用这些函数，
故将 `$CONDA_PREFIX/include/crt/math_functions.h` 中六处冲突声明
（cospi/sinpi/rsqrt 及 float 版本）注释。已自动化于 setup_env.sh 第 6 步。

### 4. WSL2 下 cuDNN 找不到 libcuda

现象：`Could not load library libcudnn_cnn_infer.so.8. Error: libcuda.so ...`

WSL2 的驱动库位于 `/usr/lib/wsl/lib/`，不在默认库路径。
解决：`export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`（已写入 scripts/eval.sh）。

### 5. WSL2 下 onnxruntime 无法导入

现象：

```text
ImportError: .../onnxruntime_pybind11_state.cpython-38-x86_64-linux-gnu.so:
cannot enable executable stack as shared object requires: Invalid argument
```

根因：该动态库的 `GNU_STACK` 标记为 `RWE`，WSL2 当前内核拒绝加载。
处理：

```bash
sudo apt-get install -y patchelf
patchelf --clear-execstack \
  $CONDA_PREFIX/lib/python3.8/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.cpython-38-x86_64-linux-gnu.so
```

验证：

```bash
readelf -l $CONDA_PREFIX/lib/python3.8/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.cpython-38-x86_64-linux-gnu.so | grep -A1 GNU_STACK
python -c 'import onnxruntime as ort; print(ort.__version__)'
```

`GNU_STACK` 应从 `RWE` 变为 `RW`。重装 onnxruntime 会覆盖该动态库，需重新执行。

ONNX 导出依赖安装：

```bash
pip install onnx==1.13.1 onnxruntime==1.15.1
python src/export/export_backbone_fpn.py
```

### 6. TensorRT 动态库 executable stack 报错

现象：`trt.Builder(logger)` 或 parser 初始化时报
`libnvinfer_builder_resource.so.8.6.1: cannot enable executable stack as shared object requires: Invalid argument`。

根因与问题 5 相同：动态库 `GNU_STACK` 标记为 `RWE`，WSL2 当前内核拒绝加载。
处理：

```bash
find $CONDA_PREFIX/lib/python3.8/site-packages/tensorrt_libs -maxdepth 1 -name "*.so*" -exec patchelf --clear-execstack {} \;
```

运行前需将 TensorRT 与 torch 的动态库加入搜索路径：

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$CONDA_PREFIX/lib/python3.8/site-packages/torch/lib:$CONDA_PREFIX/lib/python3.8/site-packages/tensorrt_libs:$LD_LIBRARY_PATH
```

注意：pip `tensorrt` 包只提供运行时库，不提供编译 plugin 所需的 TensorRT SDK 头文件。

### 7. TensorRT SDK 头文件与 plugin 编译

pip `tensorrt` 只提供运行时库；编译 plugin 需要 TensorRT SDK 头文件（NvInfer.h / NvInferPlugin.h）。
SDK 压缩包（约 2.0 GiB）从 NVIDIA 下载并解压：

```bash
aria2c -x 16 -s 16 -k 1M -o TensorRT-8.6.1.6.tar.gz https://developer.nvidia.com/compute/machine-learning/tensorrt/secure/8.6.1/tars/TensorRT-8.6.1.6.linux.x86_64-gnu.cuda-11.8.tar.gz
tar -xzf TensorRT-8.6.1.6.tar.gz
```

编译 DAF plugin：

```bash
python src/trt/generate_daf_plugin.py --output src/trt/deformable_aggregation_plugin.cu
nvcc -shared -Xcompiler -fPIC -std=c++14 -ccbin g++-11 -I/tmp/TensorRT-8.6.1.6/include -I$CONDA_PREFIX/include src/trt/deformable_aggregation_plugin.cu -o outputs/trt/libdeformable_aggregation_plugin.so -L$CONDA_PREFIX/lib/python3.8/site-packages/tensorrt_libs -l:libnvinfer.so.8 -lcudart
```

链接使用 `-l:libnvinfer.so.8`：wheel 目录内只有带版本号的 so，没有 `libnvinfer.so` 软链接。

## 数据工作流记录


- 大文件下载：aria2c 16 连接可达约 36 MB/s（pip 单线程约 2 MB/s）。
  同法用于 298 GB nuScenes 下载。
- nuScenes 直链：主数据（mini/meta/blobs/CAN bus）托管于公开 CloudFront，无需登录；
  map expansion 需账号下载。
- 磁盘优化：部署官方 checkpoint 无需训练，仅解压 val 场景传感器文件
  （约 15 GB，而非 350 GB）。train 的 info pkl 从元数据生成，供 kmeans anchor
  聚类使用（converter 已 patch 跳过文件存在性检查）。
