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
| 4 | DAF 导出路径 | 待做 | custom op 注册或明确 plugin 方案；数值对齐 |
| 5 | `feature_maps_format`、`torch.tile`、`atan2`、in-place 改写 | 待做 | 无 graph break；数值对齐 |
| 6 | 跨帧状态显式化 | 待做 | 状态输入/输出固定；单帧与跨帧分别对齐 |
| 7 | detection-only ONNX 导出 | 待做 | checker、ONNX Runtime 通过 |
| 8 | 端到端检测输出对比 | 待做 | 与 PyTorch baseline 对齐 |

## 当前基准

- ResNet50 + FPN 导出已完成，ONNX 输出四尺度特征：
  `[1,6,256,64,176]`、`[1,6,256,32,88]`、`[1,6,256,16,44]`、`[1,6,256,8,22]`。
- det_head 单帧 reference 已保存：`outputs/reference/det_head_ref.pt`。
- DAF custom op 使用 atomicAdd，重复运行存在数值抖动；后续对比需设置容差或多次运行。
- flash-attn 已替换为显式 MHA，显式输出保存在：`outputs/reference/det_head_ref_explicit_mha.pt`。
- 下一步：处理 DAF 导出路径。

## 暂不处理

- map_head、motion_plan_head；
- TensorRT plugin 与 INT8；
- 完整跨帧 runtime。