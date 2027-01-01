# ONNX 导出分步验证

## 目标

检测链路导出为 ONNX。图内包含 ResNet50、FPN、det_head 主体、跨帧状态对齐与状态缓存；图像预处理、instance_id、topk/decode 留在图外或 runtime。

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
| 6 | 跨帧状态显式化（PyTorch 路径） | 完成 | `InstanceBank` 三个环节逐位等价；见 results/reference/det_head_temporal.json |
| 7 | detection-only ONNX 导出 | 完成 | ONNX checker 通过；TensorRT FP32 engine 构建与推理通过 |
| 8 | 端到端检测输出对比 | 完成（PyTorch 路径 + TensorRT FP32） | 后处理 label mismatch 均为 0；TensorRT 路径 top100 框中心误差约 1.7cm |
| 9 | 时序状态进图 | 完成 | 两帧连续推理：冷启动 + 缓存状态；TensorRT FP32 engine 端到端对比 |
| 10 | val 全集指标对比 | 完成 | rebuilt-plugin FP32 检测 NDS `0.5234491`，作为 FP16 验收基线 |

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

### 时序状态（步骤 9）

- 上游 `InstanceBank` 的 `get`/`update`/`cache` 与显式实现逐位等价：12 项对比全部 `0.000e+00`，见 results/reference/det_head_temporal.json。
- 冷启动与有历史是两条计算路径不同的时序注意力（key 长度 900 与 600），用显式 `has_history` 区分，
  图内统一为 900 长度 key 并以 `key_padding_mask` 屏蔽填充位，softmax 分母与上游一致。
- 显式状态与上游缓存路径的检测结果：frame0 框中心误差均值 `1.99e-06 m`、frame1 `1.81e-05 m`，
  label mismatch 均为 0；同输入重复运行的噪声地板为 `5.77e-05`（classification max_abs_diff）。
- 时序 ONNX：`outputs/onnx/det_head_temporal.onnx`（130.40 MiB），11 输入 9 输出，
  含 6 个 DAF custom node，topk 导出为 `TopK` + `GatherElements`。
- 时序 TensorRT FP32 engine：`outputs/trt/det_head_temporal_fp32.engine`（227.19 MiB）。
- 时序 TensorRT vs PyTorch：frame0 原始张量差异与单帧基线同量级（classification max_abs_diff `0.1454`，
  单帧为 `0.1453`），说明状态进图未引入额外误差；frame1 label mismatch=1，top100 框中心误差均值 `2.1mm`。
  记录见 results/trt/tensorrt_temporal_fp32.*。
- val 全集检测指标：rebuilt-plugin TensorRT FP32 NDS `0.5234491`，与 PyTorch baseline `0.5247`
  差 `-0.0012509`；mAP `0.4163881` 对 `0.4142`。记录见 results/eval_trt_det/metrics_summary.json。

### 指标级结果

在 nuScenes val 全部 6019 帧上跑 TensorRT FP32 检测链路，跨帧状态由图输出携带，
与官方 checkpoint 的 PyTorch baseline 对比（results/eval_trt_det/metrics_summary.json）：

| 指标 | TensorRT FP32 | PyTorch baseline | 差值 |
|---|---|---|---|
| NDS | 0.5234491 | 0.5247 | -0.0012509 |
| mAP | 0.4163881 | 0.4142 | +0.0021881 |
| mATE | 0.5631 | 0.5570 | +0.0061 |
| mASE | 0.2777 | 0.2765 | +0.0012 |
| mAOE | 0.5444 | 0.5312 | +0.0132 |
| mAVE | 0.2721 | 0.2676 | +0.0045 |
| mAAE | 0.1901 | 0.1921 | -0.0020 |

NDS 与 baseline 差 `-0.0012509`。上一版 FP32 全量结果为 `0.5246694`；两次全量 FP32 的 NDS 绝对差
为 `0.0012204`。当前 rebuilt-plugin 结果是 FP16 验收基线；运行间记录见
results/eval_trt_det/fp32_repeatability.json。推理耗时 496.4s / 6019 帧。

### topk 敏感性

检测链路有两处 topk：`update` 中从 900 个实例取当前帧 top 300，`cache` 中取 600 个写入下一帧缓存。
两者都作用在实例分数上，而 fp16 下大量实例分数并列，任意微小数值扰动都可能让边界实例换人。

已测得（results/reference/det_head_temporal.json）：

| 对比 | cls max_abs_diff | 检测框中心误差均值 | 最大 | label mismatch |
|---|---|---|---|---|
| 同实现重复运行 | `5.77e-05` | — | — | — |
| 上游 CUDA extension DAF → 注册 custom op DAF | `2.59e-02` | `0.094 m` | `16.06 m` | 0 |
| 上游缓存路径 → 显式时序状态 | `8.96e-05` | `1.99e-06 m` | `1.05e-05 m` | 0 |

即：算子实现差异（cls 差 `2.59e-02`）已足以让检测框产生米级差异，而状态显式化本身
（cls 差 `8.96e-05`）与噪声地板同量级、检测框差异在微米级。TensorRT FP32 与 PyTorch 的 cls 差异
（`0.145`）比前者更大，因此换人更频繁，frame1 出现 1 次 label mismatch。

结论：**逐张量对齐不是有效的验收指标，指标级对齐才是**。换人确实发生：当前 full-val FP32 与
PyTorch baseline 的 NDS / mAP 差为 `1.25e-03 / 2.19e-03`；两次 FP32 run 的绝对差为
`1.22e-03 / 1.37e-03`。后续 FP16 / INT8 的验收以本节基线为准。

FP16 在构建前固定判定阈值：`NDS >= 0.517964`、`mAP >= 0.410903`。该阈值是当前 FP32
基线减 `0.005485`；容差取已观察到的 FP32 跨 rebuild 最大指标绝对差 `0.0013714` 的 4 倍。

## 后续步骤

1. **FP16 engine**：plugin 已支持 FP16（FP32 累加后一次性转换），需构建 FP16 engine，并按上节
   FP32 基线和固定阈值比对检测指标。逐张量差异不作验收依据。
2. **INT8**：plugin 目前仅支持 FP32/FP16，INT8 需要额外处理。
3. **instance_id 生成**：图外 runtime 依据 `temp_confidence` 与上一帧 ID 继承生成，需补实现。
4. **ORT custom-op backend**：执行验证已由 TensorRT plugin 完成；ORT 侧仍需 custom-op backend。
5. **其余四个任务**：检测链路的部署边界已验证，map_head 与 motion_plan_head 可沿用同一套
   状态显式化与 plugin 方案推广。

### 环境注意

TensorRT SDK 头文件位于 `/tmp/TensorRT-8.6.1.6`，不持久化；重建环境后需重新下载见 `docs/setup.md` 问题 7。

### 复现命令

```bash
python src/export/export_det_head_onnx.py
python src/trt/verify_daf_plugin.py
python src/trt/build_and_run_det_head.py
python src/trt/compare_det_head_tensorrt.py
python src/export/reference_det_head_temporal.py
python src/export/export_det_head_temporal_onnx.py
python src/trt/build_and_run_det_head_temporal.py
python src/eval/eval_det_head_tensorrt.py
```

## 暂不处理

- map_head、motion_plan_head；
- INT8 量化；
- 完整跨帧 runtime（instance_id 与状态搬运）。
