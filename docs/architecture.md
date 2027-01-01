# SparseDrive-S 检测链路架构与部署边界

## 范围

本文记录检测链路拆解结论。工程目标仍为 SparseDrive-S 五任务全流程；当前优先完成 3D 检测部署，跟踪、在线建图、运动预测与规划作为后续扩展。本文不覆盖训练与损失。

依据：上游 `swc-17/SparseDrive` commit `fbadea6`，配置 `projects/configs/sparsedrive_small_stage2.py`，实现位于 `projects/mmdet3d_plugin/models/`。

## 1. 推理主链

```text
img [B,6,3,256,704]
  -> ResNet50
  -> FPN
  -> det_head
  -> 900 个原始检测预测
  -> topk 300 + decode
  -> boxes_3d [B,300,10]
```

检测头包含跨帧状态。当前实现中，`InstanceBank` 保存上一帧 600 个实例；有历史时，第一层 decoder 后将其与当前帧 top 300 合并为 900 个实例，最后一层后缓存 top 600。导出时状态张量已显式化，缓存由图输出提供。

## 2. 输入契约

| 输入 | 形状 | 说明 |
|---|---|---|
| `img` | `[B,6,3,256,704]` | 6 路相机，已完成 resize/crop/normalize |
| `projection_mat` | `[B,6,4,4]` | `lidar2img`，已包含外参与内参 |
| `image_wh` | `[B,6,2]` | 图像宽高，用于采样坐标归一化 |
| `time_interval` | `[B]` | 当前帧与上一帧的时间差（秒） |
| `T_global_prev` | `[B,4,4]` | 上一帧 ego 位姿 |
| `T_global_inv_cur` | `[B,4,4]` | 当前帧 ego 位姿逆矩阵 |
| 检测状态 | 见下表 | 上一帧缓存 |

检测链路不使用 `ego_status` 和 `gt_ego_fut_cmd`；它们属于规划或训练输入。部署时 `T_global`/`T_global_inv` 需从 `img_metas` 转为显式张量。

### 检测状态（导出契约）

导出图是帧级状态机：上一帧的缓存作为显式张量进入，刷新后的缓存作为显式张量输出。

| 状态 | 形状 | 说明 |
|---|---|---|
| `cached_feature` | `[B,600,256]` | 上一帧实例特征 |
| `cached_anchor` | `[B,600,11]` | 上一帧 anchor（未投影） |
| `confidence` | `[B,600]` | 上一帧缓存的 confidence |
| `mask` | `[B]` | 时间间隔有效性，`\|dt\| <= 2s` |
| `has_history` | `[B]` | 是否存在上一帧缓存，与 `mask` 含义不同 |
| `time_interval` | `[B]` | 帧间隔秒数，图内为 0 时回退到默认 0.5 |
| `T_global_prev` | `[B,4,4]` | 上一帧位姿 |
| `T_global_inv_cur` | `[B,4,4]` | 当前帧位姿逆矩阵 |

图输出追加 `cached_feature_out`、`cached_anchor_out`、`confidence_out` 与 `temp_confidence`。
`instance_id` 仍在图外，由 runtime 依据 `temp_confidence` 与上一帧 ID 继承生成。

`mask` 与 `has_history` 必须分开：上游 `InstanceBank.get` 在无缓存时走一条完全不同的时序注意力
路径（key 退化为 900 个当前实例的自注意力，value 跳过 `fc_before`），与「有缓存但时间间隔过大」
不是同一种情况，只用一个有效性掩码无法同时表达。

## 3. 输出契约

### det_head 原始输出

| 输出 | 形状 | 说明 |
|---|---|---|
| `classification[-1]` | `[B,900,10]` | 10 类 logits |
| `prediction[-1]` | `[B,900,11]` | 更新后的 anchor |
| `quality[-1]` | `[B,900,2]` | centerness / yawness |
| `instance_feature` | `[B,900,256]` | 实例特征 |
| `anchor_embed` | `[B,900,256]` | anchor 几何编码 |
| `cached_feature_out` | `[B,600,256]` | 下一帧的实例特征缓存 |
| `cached_anchor_out` | `[B,600,11]` | 下一帧的 anchor 缓存（未投影） |
| `confidence_out` | `[B,600]` | 下一帧的 confidence 缓存 |
| `temp_confidence` | `[B,900]` | instance_id 生成所需的置信度 |

### 后处理输出

| 输出 | 形状 | 说明 |
|---|---|---|
| `boxes_3d` | `[B,300,10]` | `x,y,z,w,l,h,yaw,vx,vy,vz` |
| `scores_3d` | `[B,300]` | 综合分数：分类分数 × sigmoid(centerness) |
| `labels_3d` | `[B,300]` | 类别 |
| `cls_scores` | `[B,300]` | 原始分类分数 |
| `instance_ids` | `[B,300]` | 跟踪 ID |

后处理实际返回 list，每个元素对应一个样本；上表为按 batch 聚合后的形状。

## 4. 阶段形状

| 阶段 | 输出形状 |
|---|---|
| 输入 | `[B,6,3,256,704]` |
| ResNet50 stage 0 | `[B,6,256,64,176]` |
| ResNet50 stage 1 | `[B,6,512,32,88]` |
| ResNet50 stage 2 | `[B,6,1024,16,44]` |
| ResNet50 stage 3 | `[B,6,2048,8,22]` |
| FPN level 0 | `[B,6,256,64,176]` |
| FPN level 1 | `[B,6,256,32,88]` |
| FPN level 2 | `[B,6,256,16,44]` |
| FPN level 3 | `[B,6,256,8,22]` |

DFA 使用展平格式：`col_feats [B,89760,256]`、`spatial_shape [6,4,2]`、`scale_start_index [6,4]`。其中 `89760 = 6 × (64×176 + 32×88 + 16×44 + 8×22)`。

## 5. 检测头结构

- 900 个 3D anchor，每个 11 维：`x,y,z,w,l,h,sin_yaw,cos_yaw,vx,vy,vz`；`w,l,h` 为 log 空间，decode 时取 `exp`。
- 6 层 decoder。第一层为单帧层，操作顺序 `deformable → ffn → norm → refine`；后 5 层为 `temp_gnn → gnn → norm → deformable → ffn → norm → refine`。
- `deformable` 为每个 anchor 生成 13 个 3D 关键点，投影到 6 个相机，在 4 个 FPN 尺度上采样；输出 `[B,900,256]`，与 instance feature 拼接为 `[B,900,512]`，再由 FFN 映射回 256。
- `refine` 输出 anchor `[B,900,11]`、分类 `[B,900,10]`、quality `[B,900,2]`。
- 后处理使用最后一层输出；先 topk 300，再用 quality centerness 重排序，box decode 后输出 300 个检测框。
- 当前模型带 `instance_id`，后处理对 900 个 anchor 做 topk，而不是对 `900×10` 个 anchor-class 对做 topk。

## 6. 部署边界

| 模块 | 位置 | 说明 |
|---|---|---|
| 图像预处理 | 图外 | resize/crop/normalize；构造 `projection_mat`、`image_wh`、`timestamp` |
| ResNet50 + FPN | 图内 | 标准 Conv/BN/ReLU/FPN |
| det_head 主体 | 图内 | 需 DAF plugin、flash-attn 替换；状态对齐随 det_head 进图 |
| 跨帧状态对齐 | 图内 | `InstanceBank.get` 的 anchor 投影；已改为显式 `T_global`/`time_interval` 张量 |
| 时序注意力分支 | 图内 | 冷启动与有历史两条路径统一为 900 长度 key，用 `key_padding_mask` 屏蔽填充位 |
| 状态缓存 | 图内 | top 600 缓存作为图输出；下一帧状态管理由 runtime 搬运 |
| instance_id | 图外 | 数据依赖（ID 继承与 `prev_id` 计数器），依据 `temp_confidence` 生成 |
| topk / decode | 图外 | 动态 shape、`.cpu()`、`.numpy()` |
| DFA | 图内 plugin | 自定义 CUDA 算子，W6-7 处理 |
| flash-attn | 图内改写 | 替换为可导出的显式 MHA |

## 7. 算子审计

环境：PyTorch 1.13.1、ONNX opset 17。

| 算子/位置 | 状态 | 处理 |
|---|---|---|
| Conv/BN/ReLU/LayerNorm/Linear/softmax/matmul | 可导出 | 保持 |
| `FlashAttention` | 阻塞 | 替换为显式 MHA；当前硬编码 CUDA + fp16 |
| `DeformableAggregation` | 阻塞 | TensorRT plugin；W6-7 |
| `feature_maps_format` | graph break | 含 `.cpu().numpy().tolist()`；改为纯 tensor 实现 |
| `InstanceBank.get` 的 `np.stack` / `img_metas` | graph break | 改为显式 `T_global` 张量，anchor 投影用纯 tensor |
| `torch.tile` | 不支持 | 替换为 `repeat` |
| `atan2` | 不支持 | decode 留在图外，或自定义分解 |
| refine 中的 in-place index 写入 | exporter 错误 | 改为 `torch.cat` 构造输出 |
| `topk` / `argmax` / 动态索引 | 图外 | 后处理或 runtime |
| `get_instance_id` 的动态索引 | 数据依赖 | 移到 runtime |
| `.cpu()` / `.numpy()` | 图外 | 后处理 |
| `grid_sample` 回退路径 | 可导出，TRT 支持不确定 | 仅作为备选，不作为最终路径 |
| `_native_multi_head_attention` | 不支持 | 使用显式 MHA 分解 |
| `InstanceBank.cache` 的 in-place 置信度写入 | exporter 错误 | 改为 `torch.cat` 构造 |
| `InstanceBank.update` / `cache` 的 topk | 可导出 | 保留在图内，导出为 `TopK` + `GatherElements` |

## 8. ONNX 导出入口

检测优先的导出目标：

```text
图输入：
  img
  projection_mat
  image_wh
  time_interval
  mask
  has_history
  T_global_prev
  T_global_inv_cur
  上一帧状态张量：
    cached_feature [B,600,256]
    cached_anchor  [B,600,11]
    confidence     [B,600]

图输出：
  classification[-1] [B,900,10]
  prediction[-1]     [B,900,11]
  quality[-1]        [B,900,2]
  instance_feature   [B,900,256]
  anchor_embed       [B,900,256]
  cached_feature_out [B,600,256]
  cached_anchor_out  [B,600,11]
  confidence_out     [B,600]
  temp_confidence    [B,900]

图外 / runtime：
  instance_id 生成与继承
  下一帧状态搬运
  topk / decode / CPU 输出
```

导出验收条件：

1. ONNX 图中无 `.cpu()` / `.numpy()` graph break；
2. DAF 以自定义算子注册，TensorRT plugin 已实现；
3. flash-attn 已替换为可导出 MHA，并完成数值对齐；
4. 检测输出与 PyTorch baseline 在相同输入下对齐；
5. top 600 缓存、instance_id、topk/decode 不在 TensorRT 图内；状态对齐随 det_head 进图；
6. 跨帧状态显式化后，两帧连续推理与 PyTorch 缓存路径一致。

## 9. 结论

检测链路的部署边界为：**ResNet50 + FPN + det_head 主体、跨帧状态对齐与状态缓存进图；预处理、instance_id 与 topk/decode 留在图外/runtime。**

当前完成检测链路结论；map_head、motion/planning 作为后续扩展，不阻塞检测导出。
