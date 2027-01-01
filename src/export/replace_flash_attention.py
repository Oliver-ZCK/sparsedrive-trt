#!/usr/bin/env python3
"""Replace flash attention in det_head with an explicit exportable MHA.

The replacement is first validated against the original det_head output using
the same real val frame and empty temporal state.
"""

import argparse
import copy
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_SD_ROOT = Path.home() / "projects" / "SparseDrive"
DEFAULT_CONFIG = DEFAULT_SD_ROOT / "projects/configs/sparsedrive_small_stage2.py"
DEFAULT_CHECKPOINT = DEFAULT_SD_ROOT / "ckpt/sparsedrive_stage2.pth"
DEFAULT_OUTPUT = Path.home() / "projects" / "sparsedrive-trt" / "outputs" / "reference" / "det_head_ref_explicit_mha.pt"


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


class ExplicitMultiheadAttention(nn.Module):
    """Explicit MHA matching mmcv MultiheadAttention math for export."""

    def __init__(self, flash) -> None:
        super().__init__()
        self.embed_dims = flash.embed_dims
        self.num_heads = flash.num_heads
        self.head_dim = self.embed_dims // self.num_heads
        if self.embed_dims % self.num_heads:
            raise ValueError("embed_dims must be divisible by num_heads")

        old_attn = flash.attn
        self.in_proj_weight = nn.Parameter(old_attn.in_proj_weight.detach().clone())
        self.in_proj_bias = nn.Parameter(old_attn.in_proj_bias.detach().clone())
        device = old_attn.in_proj_weight.device
        self.in_proj_weight = self.in_proj_weight.to(device)
        self.in_proj_bias = self.in_proj_bias.to(device)
        self.out_proj = nn.Linear(self.embed_dims, self.embed_dims, bias=True).to(device)
        with torch.no_grad():
            self.out_proj.weight.copy_(old_attn.out_proj.weight)
            self.out_proj.bias.copy_(old_attn.out_proj.bias)

        # Keep residual dropout semantics, but avoid sharing modules with the old object.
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
        q = F.linear(query, self.in_proj_weight[:embed_dims], self.in_proj_bias[:embed_dims])
        k = F.linear(key, self.in_proj_weight[embed_dims:2 * embed_dims], self.in_proj_bias[embed_dims:2 * embed_dims])
        v = F.linear(value, self.in_proj_weight[2 * embed_dims:], self.in_proj_bias[2 * embed_dims:])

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


def replace_det_flash_attention(det_head):
    from projects.mmdet3d_plugin.models.attention import MultiheadFlashAttention

    replaced = []
    for index, layer in enumerate(det_head.layers):
        if isinstance(layer, MultiheadFlashAttention):
            det_head.layers[index] = ExplicitMultiheadAttention(layer)
            replaced.append(index)
    if not replaced:
        raise RuntimeError("No MultiheadFlashAttention modules found in det_head")
    return replaced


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
        diffs = [
            float((a - b).abs().max().item())
            for a, b in zip(left[key], right[key])
        ]
        max_diffs[key] = max(diffs)
    for key in ["instance_feature", "anchor_embed"]:
        max_diffs[key] = float((left[key] - right[key]).abs().max().item())
    max_diffs["instance_id_equal"] = bool(torch.equal(left["instance_id"], right["instance_id"]))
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
    args = parser.parse_args()

    args.config = args.config.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.sd_root = args.sd_root.expanduser().resolve()
    os.chdir(args.sd_root)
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

    replaced_indices = replace_det_flash_attention(model.head.det_head)
    print("Replaced flash-attn layer indices:", replaced_indices)
    replaced_output = run_det_head(model, img, metas)

    compare_outputs(original_output, replaced_output, "flash", "explicit_mha")

    output = {
        "sample_index": args.sample_index,
        "classification": [x.detach().cpu() for x in replaced_output["classification"]],
        "prediction": [x.detach().cpu() for x in replaced_output["prediction"]],
        "quality": [x.detach().cpu() for x in replaced_output["quality"]],
        "instance_feature": replaced_output["instance_feature"].detach().cpu(),
        "anchor_embed": replaced_output["anchor_embed"].detach().cpu(),
        "instance_id": replaced_output["instance_id"].detach().cpu(),
        "projection_mat": projection_mat.detach().cpu(),
        "image_wh": image_wh.detach().cpu(),
        "timestamp": timestamp.detach().cpu(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    print(f"Saved explicit-MHA reference: {args.output}")


if __name__ == "__main__":
    main()