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
| 4 | DAF 导出路径 | 进行中 | 已注册 custom op；TensorRT 解析到达 plugin 查找，缺 plugin creator |
| 5 | `feature_maps_format`、`torch.tile`、`atan2`、in-place 改写 | 完成 | ONNX checker 通过；original vs export-friendly 数值对齐 |
| 6 | 跨帧状态显式化 | 完成 | PyTorch 显式状态恢复通过；两帧输出与 state shape 对齐 |
| 7 | detection-only ONNX 导出 | 进行中 | ONNX checker 通过并生成完整图；ORT 执行待 custom-op 后端 |
| 8 | 端到端检测输出对比 | 完成（PyTorch 路径） | 后处理 matched box center 误差约 0.3mm；label mismatch 0；ONNX 执行待 plugin |

## 当前基准

- ResNet50 + FPN 导出已完成，ONNX 输出四尺度特征：
  `[1,6,256,64,176]`、`[1,6,256,32,88]`、`[1,6,256,16,44]`、`[1,6,256,8,22]`。
- det_head 单帧 reference 已保存：`outputs/reference/det_head_ref.pt`。
- DAF custom op 使用 atomicAdd，重复运行存在数值抖动；后续对比需设置容差或多次运行。
- flash-attn 已替换为显式 MHA，显式输出保存在：`outputs/reference/det_head_ref_explicit_mha.pt`。
- DAF custom op ONNX 已保存：`outputs/onnx/daf_custom_op.onnx`。
- PyTorch CUDA op 与注册 custom op 的 `max_abs_diff` 约 `1.07e-06`。
- ORT custom-op 后端尚未实现，执行验证留到 plugin 阶段。
- TensorRT 8.6.1 已能解析到 `sparsedrive::deformable_aggregation`，当前失败点为缺少同名 plugin creator；记录见 `results/trt/inspect_onnx_tensorrt.*`。
- detection-only ONNX 已生成：`outputs/onnx/det_head_single_frame.onnx`（128.77 MiB）。
- ONNX 图含 6 个 DAF custom nodes；无 `Atan/Atan2` 导出。
- 两帧状态 reference 已保存：`outputs/reference/det_head_two_frame_ref.pt`。
- 显式状态恢复 reference 已保存：`outputs/reference/det_head_explicit_state_ref.pt`。
- 显式恢复与自然缓存路径的 `max_abs_diff`：`classification=0.0074`、`prediction=0.0054`、`instance_feature=0.0153`、`anchor_embed=0.0159`；`instance_id` 完全一致。
- PyTorch 后处理对比已完成：matched box center 误差均值约 `0.30mm`、最大约 `1.75mm`；label mismatch 为 `0`；score 差异约 `2e-5`。
- 直接按排名对比会出现较大差异，原因是分数微小变化导致排序换位；matched 对比更能反映框本身的一致性。
- 下一步：进入 DAF plugin / ORT custom-op 后端，完成真实 ONNX 执行验证。

## 暂不处理

- map_head、motion_plan_head；
- TensorRT plugin 与 INT8；
- 完整跨帧 runtime。
