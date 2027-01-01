#!/usr/bin/env python3
"""Export a single-frame detection-only det_head graph.

This export uses:
- explicit MHA instead of flash-attn;
- registered sparsedrive::deformable_aggregation custom op;
- tensorized feature_maps_format;
- repeat instead of torch.tile;
- no instance_id/top600 state in the exported graph;
- export-friendly refine forward without in-place indexed writes.

Post-processing, tracking state, map/motion/planning remain outside ONNX.
"""

import argparse
import copy
import math
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn


DEFAULT_SD_ROOT = Path.home() / "projects" / "SparseDrive"
DEFAULT_CONFIG = DEFAULT_SD_ROOT / "projects/configs/sparsedrive_small_stage2.py"
DEFAULT_CHECKPOINT = DEFAULT_SD_ROOT / "ckpt/sparsedrive_stage2.pth"
DEFAULT_OUTPUT = Path.home() / "projects" / "sparsedrive-trt" / "outputs/onnx/det_head_single_frame.onnx"
SCRIPT_DIR = Path(__file__).resolve().parent


def unwrap_data_container(value):
    if hasattr(value, "data"):
        value = value.data
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return value[0]
    return value


def load_sample(config_path: Path, sample_index: int, sd_root: Path):
    sys.path.insert(0, str(sd_root))
    from mmcv import Config
    from mmcv.parallel import collate
    from mmdet.datasets import build_dataset
    import importlib

    importlib.import_module("projects.mmdet3d_plugin")
    cfg = Config.fromfile(str(config_path))
    dataset = build_dataset(cfg.data.test)
    item = dataset[sample_index]
    data = collate([item])
    return (
        unwrap_data_container(data["img"]),
        data["timestamp"],
        data["projection_mat"],
        data["image_wh"],
    )


def build_model(config_path: Path, checkpoint_path: Path, device: torch.device, sd_root: Path):
    sys.path.insert(0, str(sd_root))
    from mmcv import Config
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.models import build_detector
    import importlib

    importlib.import_module("projects.mmdet3d_plugin")
    cfg = Config.fromfile(str(config_path))
    cfg.model.pretrained = None
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    wrap_fp16_model(model)
    load_checkpoint(model, str(checkpoint_path), map_location="cpu")
    return model.to(device).eval()


def register_daf_custom_op():
    # The smoke-test script owns registration logic and can be reused here.
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from export_daf_custom_op import DeformableAggregationCustomOp

    return DeformableAggregationCustomOp.register()


def tensor_feature_maps_format(feature_maps):
    """Pure-tensor version of feature_maps_format for fixed four-level input."""
    if not isinstance(feature_maps, (list, tuple)) or len(feature_maps) != 4:
        return feature_maps

    first = feature_maps[0]
    batch_size, num_cams, channels = first.shape[:3]
    sizes = [(64, 176), (32, 88), (16, 44), (8, 22)]

    flattened = []
    for feat, (height, width) in zip(feature_maps, sizes):
        feat = feat.reshape(batch_size, num_cams, channels, height * width)
        flattened.append(feat)

    col_feats = torch.cat(flattened, dim=-1)
    col_feats = col_feats.permute(0, 1, 3, 2).flatten(1, 2)
    spatial_shape = torch.tensor(sizes, dtype=torch.int32, device=first.device).repeat(num_cams, 1).reshape(num_cams, len(sizes), 2)
    scale_start_index = (spatial_shape[..., 0] * spatial_shape[..., 1]).flatten().cumsum(dim=0)
    scale_start_index = torch.cat([torch.zeros(1, dtype=scale_start_index.dtype, device=scale_start_index.device), scale_start_index[:-1]])
    scale_start_index = scale_start_index.reshape(num_cams, len(sizes))
    return [col_feats, spatial_shape, scale_start_index]


class ExplicitMultiheadAttention(nn.Module):
    def __init__(self, flash) -> None:
        super().__init__()
        self.embed_dims = flash.embed_dims
        self.num_heads = flash.num_heads
        self.head_dim = self.embed_dims // self.num_heads
        if self.embed_dims % self.num_heads:
            raise ValueError("embed_dims must be divisible by num_heads")

        old_attn = flash.attn
        device = old_attn.in_proj_weight.device
        self.in_proj_weight = nn.Parameter(old_attn.in_proj_weight.detach().clone()).to(device)
        self.in_proj_bias = nn.Parameter(old_attn.in_proj_bias.detach().clone()).to(device)
        self.out_proj = nn.Linear(self.embed_dims, self.embed_dims, bias=True).to(device)
        with torch.no_grad():
            self.out_proj.weight.copy_(old_attn.out_proj.weight)
            self.out_proj.bias.copy_(old_attn.out_proj.bias)
        self.proj_drop = copy.deepcopy(flash.proj_drop)
        self.dropout_layer = copy.deepcopy(flash.dropout_layer)

    def forward(
        self,
        query,
        key=None,
        value=None,
        identity=None,
        query_pos=None,
        key_pos=None,
        attn_mask=None,
        key_padding_mask=None,
        **kwargs,
    ):
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if key_pos is None and query_pos is not None and query_pos.shape == key.shape:
            key_pos = query_pos
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos

        batch_size, seq_len, embed_dims = query.shape
        q = nn.functional.linear(query, self.in_proj_weight[:embed_dims], self.in_proj_bias[:embed_dims])
        k = nn.functional.linear(key, self.in_proj_weight[embed_dims:2 * embed_dims], self.in_proj_bias[embed_dims:2 * embed_dims])
        v = nn.functional.linear(value, self.in_proj_weight[2 * embed_dims:], self.in_proj_bias[2 * embed_dims:])

        q = q.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn = attn.masked_fill(attn_mask, float("-inf"))
            else:
                attn = attn + attn_mask
        if key_padding_mask is not None:
            attn = attn.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().reshape(batch_size, seq_len, embed_dims)
        out = self.out_proj(out)
        return identity + self.dropout_layer(self.proj_drop(out))


def replace_flash_attention(det_head):
    from projects.mmdet3d_plugin.models.attention import MultiheadFlashAttention

    replaced = []
    for index, layer in enumerate(det_head.layers):
        if isinstance(layer, MultiheadFlashAttention):
            det_head.layers[index] = ExplicitMultiheadAttention(layer)
            replaced.append(index)
    if not replaced:
        raise RuntimeError("No MultiheadFlashAttention modules found in det_head")
    return replaced


def export_refine_forward(
    self,
    instance_feature: torch.Tensor,
    anchor: torch.Tensor,
    anchor_embed: torch.Tensor,
    time_interval=1.0,
    return_cls=True,
):
    feature = instance_feature + anchor_embed
    output = self.layers(feature)

    refine_state = self.refine_state
    refined = output[..., refine_state] + anchor[..., refine_state]
    output = torch.cat(
        [refined, output[..., len(refine_state):]],
        dim=-1,
    )

    if self.normalize_yaw:
        normalized_yaw = torch.nn.functional.normalize(
            output[..., [6, 7]],
            dim=-1,
        )
        output = torch.cat(
            [output[..., :6], normalized_yaw, output[..., 8:]],
            dim=-1,
        )

    if self.output_dim > 8:
        if not isinstance(time_interval, torch.Tensor):
            time_interval = instance_feature.new_tensor(time_interval)
        dt = time_interval.reshape(-1, 1, 1).to(dtype=output.dtype)
        velocity = output[..., 8:] / dt + anchor[..., 8:]
        output = torch.cat([output[..., :8], velocity], dim=-1)

    cls = self.cls_layers(instance_feature) if return_cls and self.with_cls_branch else None
    quality = self.quality_layers(feature) if return_cls and self.with_quality_estimation else None
    return output, cls, quality


def export_keypoints_forward(
    self,
    anchor,
    instance_feature=None,
    T_cur2temp_list=None,
    cur_timestamp=None,
    temp_timestamps=None,
):
    from projects.mmdet3d_plugin.core.box3d import W, L, H, X, Y, Z, SIN_YAW, COS_YAW

    bs, num_anchor = anchor.shape[:2]
    size = anchor[..., None, [W, L, H]].exp()
    key_points = self.fix_scale * size
    if self.num_learnable_pts > 0 and instance_feature is not None:
        learnable_scale = (
            self.learnable_fc(instance_feature)
            .reshape(bs, num_anchor, self.num_learnable_pts, 3)
            .sigmoid()
            - 0.5
        )
        key_points = torch.cat([key_points, learnable_scale * size], dim=-2)

    rotation_mat = anchor.new_zeros([bs, num_anchor, 3, 3])
    rotation_mat[:, :, 0, 0] = anchor[:, :, COS_YAW]
    rotation_mat[:, :, 0, 1] = -anchor[:, :, SIN_YAW]
    rotation_mat[:, :, 1, 0] = anchor[:, :, SIN_YAW]
    rotation_mat[:, :, 1, 1] = anchor[:, :, COS_YAW]
    rotation_mat[:, :, 2, 2] = 1

    key_points = torch.matmul(rotation_mat[:, :, None], key_points[..., None])[..., 0]
    key_points = key_points + anchor[..., None, [X, Y, Z]]
    return key_points


def export_project_points(key_points, projection_mat, image_wh=None):
    bs, num_anchor, num_pts = key_points.shape[:3]
    pts_extend = torch.cat([key_points, torch.ones_like(key_points[..., :1])], dim=-1)
    points_2d = torch.matmul(
        projection_mat[:, :, None, None], pts_extend[:, None, ..., None]
    )[..., 0]
    points_2d = points_2d[..., :2] / torch.clamp(points_2d[..., 2:3], min=1e-5)
    if image_wh is not None:
        points_2d = points_2d / image_wh[:, :, None, None]
    return points_2d


def export_daf_forward(
    self,
    instance_feature,
    anchor,
    anchor_embed,
    feature_maps,
    metas,
    **kwargs,
):
    import projects.mmdet3d_plugin.models.blocks as det_model_blocks

    bs, num_anchor = instance_feature.shape[:2]
    key_points = export_keypoints_forward(self.kps_generator, anchor, instance_feature)
    weights = self._get_weights(instance_feature, anchor_embed, metas)

    points_2d = (
        self.project_points(key_points, metas["projection_mat"], metas.get("image_wh"))
        .permute(0, 2, 3, 1, 4)
        .reshape(bs, num_anchor, self.num_pts, self.num_cams, 2)
    )
    weights = (
        weights.permute(0, 1, 4, 2, 3, 5)
        .contiguous()
        .reshape(bs, num_anchor, self.num_pts, self.num_cams, self.num_levels, self.num_groups)
    )
    features = det_model_blocks.DAF(*feature_maps, points_2d, weights).reshape(
        bs, num_anchor, self.embed_dims
    )

    output = self.proj_drop(self.output_proj(features))
    if self.residual_mode == "add":
        output = output + instance_feature
    elif self.residual_mode == "cat":
        output = torch.cat([output, instance_feature], dim=-1)
    else:
        raise RuntimeError(f"Unsupported residual_mode: {self.residual_mode}")
    return output


def patch_deformable_modules(det_head):
    from projects.mmdet3d_plugin.models.blocks import DeformableFeatureAggregation

    # Patch the class method so every DAF module uses the branch-free export path.
    DeformableFeatureAggregation.forward = export_daf_forward
    DeformableFeatureAggregation.project_points = staticmethod(export_project_points)

    patched = []
    for index, layer in enumerate(det_head.layers):
        if isinstance(layer, DeformableFeatureAggregation):
            patched.append(index)
    if not patched:
        raise RuntimeError("No DeformableFeatureAggregation modules found in det_head")
    return patched


def patch_keypoint_generators(det_head):
    from projects.mmdet3d_plugin.models.blocks import DeformableFeatureAggregation
    from projects.mmdet3d_plugin.models.detection3d.detection3d_blocks import SparseBox3DKeyPointsGenerator

    # Patch the class method so every keypoint generator instance uses the
    # export-friendly branch-free implementation.
    SparseBox3DKeyPointsGenerator.forward = export_keypoints_forward

    patched = []
    for index, layer in enumerate(det_head.layers):
        if isinstance(layer, DeformableFeatureAggregation):
            patched.append(index)
    if not patched:
        raise RuntimeError("No DeformableFeatureAggregation modules found in det_head")
    return patched


def patch_refine_modules(det_head):
    from projects.mmdet3d_plugin.models.detection3d.detection3d_blocks import (
        SparseBox3DRefinementModule,
    )

    patched = []
    for index, layer in enumerate(det_head.layers):
        if isinstance(layer, SparseBox3DRefinementModule):
            layer.forward = types.MethodType(export_refine_forward, layer)
            patched.append(index)
    if not patched:
        raise RuntimeError("No SparseBox3DRefinementModule modules found in det_head")
    return patched


def patch_empty_instance_bank(det_head):
    bank = det_head.instance_bank

    def export_get(self, batch_size, metas=None, dn_metas=None):
        instance_feature = self.instance_feature[None].repeat(batch_size, 1, 1)
        anchor = self.anchor[None].repeat(batch_size, 1, 1)
        time_interval = instance_feature.new_full(
            (batch_size,),
            self.default_time_interval,
        )
        self.reset()
        return instance_feature, anchor, None, None, time_interval

    def export_cache(self, *args, **kwargs):
        return None

    bank.get = types.MethodType(export_get, bank)
    bank.cache = types.MethodType(export_cache, bank)


class DetHeadExport(nn.Module):
    def __init__(self, sparse_model) -> None:
        super().__init__()
        self.sparse_model = sparse_model

    def forward(self, img, projection_mat, image_wh, timestamp):
        metas = {
            "projection_mat": projection_mat,
            "image_wh": image_wh,
            "timestamp": timestamp,
            "img_metas": [],
        }
        feature_maps = self.sparse_model.extract_feat(img)
        det_output = self.sparse_model.head.det_head(feature_maps, metas)
        return (
            det_output["classification"][-1],
            det_output["prediction"][-1],
            det_output["quality"][-1],
            det_output["instance_feature"],
            det_output["anchor_embed"],
        )


def run_det_head(model, img, metas):
    det_head = model.head.det_head
    det_head.instance_bank.reset()
    if hasattr(det_head.sampler, "dn_metas"):
        det_head.sampler.dn_metas = None
    with torch.no_grad():
        feature_maps = model.extract_feat(img)
        return det_head(feature_maps, metas)


def compare_outputs(left, right, left_name, right_name):
    max_diffs = {}
    for key in ["classification", "prediction", "quality"]:
        diffs = [float((a - b).abs().max().item()) for a, b in zip(left[key], right[key])]
        max_diffs[key] = max(diffs)
    for key in ["instance_feature", "anchor_embed"]:
        max_diffs[key] = float((left[key] - right[key]).abs().max().item())
    if "instance_id" in left and "instance_id" in right:
        max_diffs["instance_id_equal"] = bool(torch.equal(left["instance_id"], right["instance_id"]))
    else:
        max_diffs["instance_id_equal"] = "excluded"
    print(f"{left_name} vs {right_name}:")
    for key, value in max_diffs.items():
        print(f"  {key}: {value}")
    return max_diffs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sd-root", type=Path, default=DEFAULT_SD_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    args.config = args.config.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.sd_root = args.sd_root.expanduser().resolve()
    os.chdir(args.sd_root)
    # Strict FP32 reference so the TensorRT comparison is not polluted by
    # cuDNN TF32 convolutions on Ampere-class GPUs.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)

    img, timestamp, projection_mat, image_wh = load_sample(args.config, args.sample_index, args.sd_root)
    img = img.to(device)
    timestamp = timestamp.to(device)
    projection_mat = projection_mat.to(device)
    image_wh = image_wh.to(device)
    metas = {
        "projection_mat": projection_mat,
        "image_wh": image_wh,
        "timestamp": timestamp,
        "img_metas": [],
    }

    model = build_model(args.config, args.checkpoint, device, args.sd_root)
    original_output = run_det_head(model, img, metas)

    daf_op = register_daf_custom_op()
    import projects.mmdet3d_plugin.models.blocks as det_model_blocks
    det_model_blocks.DAF = daf_op
    from projects.mmdet3d_plugin.models import sparsedrive as sparsedrive_module
    from projects.mmdet3d_plugin.ops import feature_maps_format as feature_maps_format_module

    sparsedrive_module.feature_maps_format = tensor_feature_maps_format
    feature_maps_format_module.feature_maps_format = tensor_feature_maps_format
    model.use_grid_mask = False

    replaced_attention = replace_flash_attention(model.head.det_head)
    patched_refine = patch_refine_modules(model.head.det_head)
    patched_deformable = patch_deformable_modules(model.head.det_head)
    patched_keypoints = patch_keypoint_generators(model.head.det_head)
    patch_empty_instance_bank(model.head.det_head)
    model.head.det_head.with_instance_id = False

    print("Replaced flash-attn layer indices:", replaced_attention)
    print("Patched refine layer indices:", patched_refine)
    print("Patched deformable layer indices:", patched_deformable)
    print("Patched keypoint generator indices:", patched_keypoints)

    patched_output = run_det_head(model, img, metas)
    compare_outputs(original_output, patched_output, "original", "export_friendly")

    wrapper = DetHeadExport(model).to(device).eval()
    input_names = ["img", "projection_mat", "image_wh", "timestamp"]
    output_names = [
        "classification",
        "prediction",
        "quality",
        "instance_feature",
        "anchor_embed",
    ]
    dummy_inputs = (img, projection_mat, image_wh, timestamp)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_inputs,
            str(args.output),
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            custom_opsets={"sparsedrive": 1},
        )

    import onnx

    onnx_model = onnx.load(str(args.output))
    onnx.checker.check_model(onnx_model)
    print(f"ONNX: {args.output}")
    print(f"size: {args.output.stat().st_size / 1024 / 1024:.2f} MiB")
    print("opset imports:")
    for entry in onnx_model.opset_import:
        print(f"  domain={entry.domain!r}, version={entry.version}")
    custom_nodes = [
        node for node in onnx_model.graph.node if node.domain == "sparsedrive"
    ]
    print(f"sparsedrive custom nodes: {len(custom_nodes)}")
    for node in custom_nodes:
        print(f"  {node.op_type}")
    print("graph outputs:")
    for value in onnx_model.graph.output:
        print("  ", value.name, [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim])

    with torch.no_grad():
        torch_outputs = wrapper(*dummy_inputs)
    torch_outputs = [x.detach().cpu() for x in torch_outputs]
    output = {
        "sample_index": args.sample_index,
        "classification": torch_outputs[0],
        "prediction": torch_outputs[1],
        "quality": torch_outputs[2],
        "instance_feature": torch_outputs[3],
        "anchor_embed": torch_outputs[4],
        "projection_mat": projection_mat.detach().cpu(),
        "image_wh": image_wh.detach().cpu(),
        "timestamp": timestamp.detach().cpu(),
    }
    torch.save(output, args.output.parent / "det_head_single_frame_export_ref.pt")
    print(f"Saved export-friendly PyTorch reference: {args.output.parent / 'det_head_single_frame_export_ref.pt'}")


if __name__ == "__main__":
    main()