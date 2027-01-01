# SparseDrive-TRT

SparseDrive-S 端到端自动驾驶模型的 TensorRT 部署与量化评测：检测、跟踪、在线建图、运动预测、规划五任务，PyTorch → ONNX → TensorRT FP16 → INT8。

上游：[swc-17/SparseDrive](https://github.com/swc-17/SparseDrive)（ICRA 2025）· 硬件：RTX 4070 Ti SUPER

## 基准结果（PyTorch）

nuScenes val（6019 帧），官方 checkpoint，与官方评测日志逐项对齐，23 项指标最大差值 0.0062：

| 任务 | 指标 | 本仓库 | 官方 | 差值 |
|---|---|---|---|---|
| 检测 | NDS / mAP | 0.5247 / 0.4142 | 0.5257 / 0.4151 | -0.0010 / -0.0009 |
| 跟踪 | AMOTA / AMOTP | 0.3716 / 1.2550 | 0.3721 / 1.2488 | -0.0005 / +0.0062 |
| 建图 | mAP | 0.5654 | 0.5656 | -0.0002 |
| 运动预测 | car EPA / minADE | 0.4916 / 0.6109 | 0.4921 / 0.6106 | -0.0005 / +0.0003 |
| 规划 | L2 / 碰撞率 | 0.6073 / 0.096% | 0.6071 / 0.097% | +0.0002 / -0.001% |

完整数据见 [results/baseline_pytorch.json](results/baseline_pytorch.json)。

## 检测链路部署进展

检测链路（ResNet50 + FPN + det_head）已导出为 ONNX 并在 TensorRT FP32 上运行。

跨帧状态是这部分的主要难点：上游 `InstanceBank` 把上一帧缓存存在 Python 属性里，且冷启动与有历史
走两条计算路径不同的时序注意力（key 长度 900 与 600，value 是否经过 `fc_before` 也不同）。
导出时把状态显式化为图输入输出，两条路径统一为 900 长度 key 并用 `key_padding_mask` 屏蔽填充位，
使 softmax 分母与上游一致。

- `InstanceBank` 的 `get`/`update`/`cache` 与显式实现逐位等价（12 项对比全部 `0.000e+00`）。
- 两帧连续推理（冷启动 + 缓存状态）的检测框中心误差均值 `1.99e-06 m`（frame0）、`1.81e-05 m`（frame1），
  label mismatch 均为 0；同输入重复运行的噪声地板为 `5.77e-05`。
- TensorRT FP32 engine 的 frame0 原始张量差异与单帧基线同量级，说明状态进图未引入额外误差。

### 指标级结果

在 nuScenes val 全部 6019 帧上跑 TensorRT FP32 检测链路（跨帧状态由图输出携带），
与官方 checkpoint 的 PyTorch baseline 对比：

| 指标 | TensorRT FP32 | PyTorch baseline | 差值 |
|---|---|---|---|
| NDS | 0.5234491 | 0.5247 | -0.0012509 |
| mAP | 0.4163881 | 0.4142 | +0.0021881 |
| mATE | 0.5631 | 0.5570 | +0.0061 |
| mASE | 0.2777 | 0.2765 | +0.0012 |
| mAOE | 0.5444 | 0.5312 | +0.0132 |
| mAVE | 0.2721 | 0.2676 | +0.0045 |
| mAAE | 0.1901 | 0.1921 | -0.0020 |

NDS 与 baseline 差 `-0.0012509`。上一版 FP32 全量结果为 `0.5246694`；两次全量 FP32 的 NDS
绝对差为 `0.0012204`，说明 DAF `atomicAdd` 与 topk 敏感性已经进入指标级运行间差异。当前
rebuilt-plugin 全量结果是 FP16 验收基线，数据与两次运行记录见
[results/eval_trt_det/metrics_summary.json](results/eval_trt_det/metrics_summary.json) 和
[results/eval_trt_det/fp32_repeatability.json](results/eval_trt_det/fp32_repeatability.json)。

### 量化验收的判据

检测链路有两处 topk 作用在实例分数上，而 fp16 下大量实例分数并列，微小数值扰动即可让边界实例换人。
已测得：仅算子实现差异（cls `max_abs_diff` `2.59e-02`）就足以让检测框产生米级差异（均值 `0.094 m`、
最大 `16.06 m`），而状态显式化本身（cls `8.96e-05`）与噪声地板同量级、检测框差异在微米级。

因此**逐张量对齐不是有效的验收指标**：FP16 / INT8 的可行性只能由检测指标（NDS/mAP）判定。
FP32 已建立指标基线（见上表）。FP16 在构建前固定判定阈值：`NDS >= 0.517964`、
`mAP >= 0.410903`。阈值为当前 FP32 基线减 `0.005485`，即已观察到的 FP32 跨 rebuild
最大指标绝对差 `0.0013714` 的 4 倍。逐张量差异只作诊断，不作通过依据。
详见 [docs/onnx_export.md](docs/onnx_export.md)。

## 路线图

- [x] W1 环境搭建
- [x] W2 PyTorch 基准（五任务与官方对齐）
- [x] W3 检测链路架构拆解与算子审计（完整五任务待扩展）
- [x] W4-5 ONNX 导出（检测链路，跨帧状态已进图）
- [x] W6-7 TensorRT FP32（deformable_aggregation plugin + 时序 engine）
- [x] W8 val 全集指标对齐（TensorRT FP32 NDS 0.5234491，作为 rebuilt-plugin 后的验收基线）
- [ ] W8-9 TensorRT FP16
- [ ] W9-10 INT8 量化（规划碰撞率对量化的敏感度）
- [ ] W10 有状态 runtime + 终局报告

## 快速开始

```bash
bash scripts/setup_env.sh       # 环境
bash scripts/download_data.sh   # 数据下载（298GB）
bash scripts/prepare_data.sh    # 数据准备
bash scripts/eval.sh            # 评测
```

环境兼容性问题（sm_89 / glibc 2.43 / WSL2）的根因与解决见 [docs/setup.md](docs/setup.md)。

## 结构

```
scripts/   环境 / 数据 / 评测
patches/   上游 SparseDrive 兼容补丁
docs/      环境记录、架构分析、量化研究
results/   基准指标与评测产物
src/       部署代码（W4 起）
```
