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

## 路线图

- [x] W1 环境搭建
- [x] W2 PyTorch 基准（五任务与官方对齐）
- [x] W3 检测链路架构拆解与算子审计（完整五任务待扩展）
- [ ] W4-5 ONNX 导出
- [ ] W6-7 TensorRT FP16（deformable_aggregation plugin）
- [ ] W8-9 INT8 量化（规划碰撞率对量化的敏感度）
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
