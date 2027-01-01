# ONNX 导出分步验证

## 目标

检测链路导出为 ONNX。图内包含 ResNet50、FPN、det_head 主体；图像预处理、top 600 缓存、instance_id、topk/decode 留在图外或 runtime。

## 原则

- 单变量推进：每一步只引入一个变化。
- 先固定 PyTorch reference，再替换算子或导出。
- 同一权重、同一输入，对比 `max_abs_diff`。
- 每一步可独立回滚。

## 步骤

| # | 内容 | 状态 | 验收 |
|---|---|---|---|
| 1 | ResNet50 + FPN ONNX 导出 | 完成 | ONNX checker、ONNX Runtime 通过；与 PyTorch 对齐 |
| 2 | det_head 单帧 PyTorch reference | 完成 | 固定一帧，保存 cls/reg/quality/instance_feature/anchor_embed |
| 3 | flash-attn 替换为显式 MHA | 完成 | 与 reference 数值对齐；最大差异见 results/reference/det_head_explicit_mha.json |
| 4 | DAF 导出路径 | 完成 | custom op 注册 + TensorRT plugin 实现；隔离对比上游 CUDA extension max_abs_diff=1.9e-06 |
| 5 | `feature_maps_format`、`torch.tile`、`atan2`、in-place 改写 | 完成 | ONNX checker 通过；original vs export-friendly 数值对齐 |
| 6 | 跨帧状态显式化 | 完成 | PyTorch 显式状态恢复通过；两帧输出与 state shape 对齐 |
| 7 | detection-only ONNX 导出 | 完成 | ONNX checker 通过；TensorRT FP32 engine 构建与推理通过 |
| 8 | 端到端检测输出对比 | 完成（PyTorch 路径 + TensorRT FP32） | 后处理 label mismatch 均为 0；TensorRT 路径 top100 框中心误差约 1.7cm |

## 当前基准

- ResNet50 + FPN 导出已完成，ONNX 输出四尺度特征：
  `[1,6,256,64,176]`、`[1,6,256,32,88]`、`[1,6,256,16,44]`、`[1,6,256,8,22]`。
- det_head 单帧 reference 已保存：`outputs/reference/det_head_ref.pt`。
- DAF custom op 使用 atomicAdd，重复运行存在数值抖动；后续对比需设置容差或多次运行。
- flash-attn 已替换为显式 MHA，显式输出保存在：`outputs/reference/det_head_ref_explicit_mha.pt`。
- DAF custom op ONNX 已保存：`outputs/onnx/daf_custom_op.onnx`。
- PyTorch CUDA op 与注册 custom op 的 `max_abs_diff` 约 `1.07e-06`。
- ORT custom-op 后端尚未实现，执行验证留到 plugin 阶段。
- DAF TensorRT plugin 已实现（src/trt/deformable_aggregation_plugin.cu，支持 FP32/FP16）；隔离对比上游 CUDA extension max_abs_diff=1.9e-06。
- detection-only ONNX 已生成：`outputs/onnx/det_head_single_frame.onnx`（128.77 MiB）。
- TensorRT FP32 engine 已构建：outputs/trt/det_head_single_frame_fp32.engine（225.11 MiB）。
- TensorRT FP32 最终检测对比：label mismatch=0，score_abs_mean=1.24e-04，top100 框中心误差均值约 3.9mm；记录见 results/trt/tensorrt_fp32.*。
- ONNX 图含 6 个 DAF custom nodes；无 `Atan/Atan2` 导出。
- 两帧状态 reference 已保存：`outputs/reference/det_head_two_frame_ref.pt`。
- 显式状态恢复 reference 已保存：`outputs/reference/det_head_explicit_state_ref.pt`。
- 显式恢复与自然缓存路径的 `max_abs_diff`：`classification=0.0074`、`prediction=0.0054`、`instance_feature=0.0153`、`anchor_embed=0.0159`；`instance_id` 完全一致。
- PyTorch 后处理对比已完成：matched box center 误差均值约 `0.30mm`、最大约 `1.75mm`；label mismatch 为 `0`；score 差异约 `2e-5`。
- 直接按排名对比会出现较大差异，原因是分数微小变化导致排序换位；matched 对比更能反映框本身的一致性。
- 下一步：构建 FP16 engine 并对比检测结果，随后将跨帧状态接入导出图。

## 后续步骤

1. **FP16 engine**：plugin 已支持 FP16（FP32 累加后一次性转换），需构建 FP16 engine 并用 `src/trt/compare_det_head_tensorrt.py` 对比检测结果。
2. **INT8**：plugin 目前仅支持 FP32/FP16，INT8 需要额外处理。
3. **跨帧状态接入导出图**：当前导出图为单帧空状态，`InstanceBank` 的 cached_feature / cached_anchor / confidence 需改为显式输入输出。
4. **val 全集指标对比**：目前仅对比了 1 帧的 300 个框；最终验收需要 6019 帧的 NDS/mAP。
5. **ORT custom-op backend**：执行验证已由 TensorRT plugin 完成；ORT 侧仍需 custom-op backend。

### 环境注意

TensorRT SDK 头文件位于 `/tmp/TensorRT-8.6.1.6`，不持久化；重建环境后需重新下载见 `docs/setup.md` 问题 7。

### 复现命令

```bash
python src/export/export_det_head_onnx.py
python src/trt/verify_daf_plugin.py
python src/trt/build_and_run_det_head.py
python src/trt/compare_det_head_tensorrt.py
```

## 暂不处理

- map_head、motion_plan_head；
- INT8 量化；
- 完整跨帧 runtime。
