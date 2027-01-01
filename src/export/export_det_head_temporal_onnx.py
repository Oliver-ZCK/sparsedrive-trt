#!/usr/bin/env python3
"""Export the detection head with explicit temporal state to ONNX.

The graph is a frame-level state machine. The previous frame's cache enters as
explicit tensors and the refreshed cache leaves as explicit tensors, so the
runtime only moves state between frames.

Graph inputs:
    img [B,6,3,256,704]        projection_mat [B,6,4,4]   image_wh [B,6,2]
    time_interval [B]           mask [B]                    has_history [B]
    T_global_prev [B,4,4]       T_global_inv_cur [B,4,4]
    cached_feature [B,600,256]  cached_anchor [B,600,11]   confidence_in [B,600]

Graph outputs:
    classification [B,900,10]   prediction [B,900,11]      quality [B,900,2]
    instance_feature [B,900,256] anchor_embed [B,900,256]
    cached_feature_out [B,600,256] cached_anchor_out [B,600,11]
    confidence_out [B,600]      temp_confidence [B,900]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

DEFAULT_SD_ROOT = Path.home() / "projects" / "SparseDrive"
DEFAULT_CONFIG = DEFAULT_SD_ROOT / "projects/configs/sparsedrive_small_stage2.py"
DEFAULT_CHECKPOINT = DEFAULT_SD_ROOT / "ckpt/sparsedrive_stage2.pth"
DEFAULT_OUTPUT = Path.home() / "projects/sparsedrive-trt/outputs/onnx/det_head_temporal.onnx"


def build_model(config_path, checkpoint_path, device, sd_root):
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


def load_sample(config_path, sample_index, sd_root):
    from reference_det_head_two_frame import load_sample as _load_sample

    return _load_sample(config_path, sample_index, sd_root)


def patch_model(model):
    """Apply every export-friendly rewrite, including the temporal state."""
    from export_det_head_onnx import (
        patch_deformable_modules,
        patch_keypoint_generators,
        patch_refine_modules,
        register_daf_custom_op,
        replace_flash_attention,
        tensor_feature_maps_format,
    )
    from temporal_det_head import patch_temporal_det_head

    import projects.mmdet3d_plugin.models.blocks as det_model_blocks
    from projects.mmdet3d_plugin.models import sparsedrive as sparsedrive_module
    from projects.mmdet3d_plugin.ops import feature_maps_format as feature_maps_format_module

    det_model_blocks.DAF = register_daf_custom_op()
    sparsedrive_module.feature_maps_format = tensor_feature_maps_format
    feature_maps_format_module.feature_maps_format = tensor_feature_maps_format
    model.use_grid_mask = False
    model.head.det_head.with_instance_id = False

    replace_flash_attention(model.head.det_head)
    patch_refine_modules(model.head.det_head)
    patch_deformable_modules(model.head.det_head)
    patch_keypoint_generators(model.head.det_head)
    patch_temporal_det_head(model.head.det_head)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sd-root", type=Path, default=DEFAULT_SD_ROOT)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--delta-time", type=float, default=0.5)
    parser.add_argument("--shift", type=float, nargs=3, default=[0.8, 0.2, 0.0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    args.config = args.config.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.sd_root = args.sd_root.expanduser().resolve()
    os.chdir(args.sd_root)

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)

    model = build_model(args.config, args.checkpoint, device, args.sd_root)
    patch_model(model)

    from temporal_det_head import TemporalDetHead, empty_state

    bank = model.head.det_head.instance_bank
    dtype = bank.instance_feature.dtype
    batch_size = 1

    img, projection_mat, image_wh, timestamp, img_metas = load_sample(
        args.config, args.sample_index, args.sd_root
    )
    img = img.to(device)
    projection_mat = projection_mat.to(device)
    image_wh = image_wh.to(device)
    timestamp = timestamp.to(device).reshape(-1)

    T_global = np.stack([np.array(m["T_global"], dtype=np.float64) for m in img_metas])
    T_global_inv = np.stack([np.array(m["T_global_inv"], dtype=np.float64) for m in img_metas])
    T_global_t = torch.tensor(T_global, dtype=torch.float32, device=device)
    T_global_inv_t = torch.tensor(T_global_inv, dtype=torch.float32, device=device)

    # The second frame sees the ego pose moved, so the anchor projection
    # between the two frames is a real transform rather than the identity.
    moved = T_global.copy()
    moved[:, :3, 3] += np.asarray(args.shift, dtype=np.float64)
    T_global_inv_moved_t = torch.tensor(
        np.linalg.inv(moved), dtype=torch.float32, device=device
    )

    cold = empty_state(bank, batch_size, device, dtype)
    time_interval = torch.full((batch_size,), args.delta_time, device=device, dtype=torch.float32)
    mask = torch.zeros(batch_size, device=device, dtype=torch.float32)
    has_history = torch.zeros(batch_size, device=device, dtype=torch.float32)

    wrapper = TemporalDetHead(model).to(device).eval()
    input_names = [
        "img",
        "projection_mat",
        "image_wh",
        "time_interval",
        "mask",
        "has_history",
        "T_global_prev",
        "T_global_inv_cur",
        "cached_feature",
        "cached_anchor",
        "confidence_in",
    ]
    output_names = [
        "classification",
        "prediction",
        "quality",
        "instance_feature",
        "anchor_embed",
        "cached_feature_out",
        "cached_anchor_out",
        "confidence_out",
        "temp_confidence",
    ]
    dummy_inputs = (
        img,
        projection_mat,
        image_wh,
        time_interval,
        mask,
        has_history,
        T_global_t,
        T_global_inv_t,
        cold["cached_feature"],
        cold["cached_anchor"],
        cold["confidence"],
    )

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
    custom_nodes = [n for n in onnx_model.graph.node if n.domain == "sparsedrive"]
    print(f"sparsedrive custom nodes: {len(custom_nodes)}")
    for node in custom_nodes:
        print(f"  {node.op_type}")
    print("graph inputs:")
    for value in onnx_model.graph.input:
        dims = [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim]
        print(f"  {value.name} {dims}")
    print("graph outputs:")
    for value in onnx_model.graph.output:
        dims = [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim]
        print(f"  {value.name} {dims}")

    op_types = sorted({n.op_type for n in onnx_model.graph.node})
    print("op types:", ", ".join(op_types))

    with torch.no_grad():
        outputs = wrapper(*dummy_inputs)
    outputs = [x.detach().cpu() for x in outputs]

    # Second frame: feed the state produced by the first frame back into the graph.
    state1 = {
        "cached_feature": outputs[5],
        "cached_anchor": outputs[6],
        "confidence": outputs[7],
    }
    frame1_inputs = (
        img,
        projection_mat,
        image_wh,
        time_interval,
        torch.ones(batch_size, device=device, dtype=torch.float32),
        torch.ones(batch_size, device=device, dtype=torch.float32),
        T_global_t,
        T_global_inv_moved_t,
        state1["cached_feature"].to(device),
        state1["cached_anchor"].to(device),
        state1["confidence"].to(device),
    )
    with torch.no_grad():
        outputs1 = wrapper(*frame1_inputs)
    outputs1 = [x.detach().cpu() for x in outputs1]

    reference = {
        "sample_index": args.sample_index,
        "delta_time": args.delta_time,
        "frame0": {
            "inputs": {
                "img": img.detach().cpu(),
                "projection_mat": projection_mat.detach().cpu(),
                "image_wh": image_wh.detach().cpu(),
                "time_interval": time_interval.detach().cpu(),
                "mask": mask.detach().cpu(),
                "has_history": has_history.detach().cpu(),
                "T_global_prev": T_global_t.detach().cpu(),
                "T_global_inv_cur": T_global_inv_t.detach().cpu(),
                "cached_feature": cold["cached_feature"].detach().cpu(),
                "cached_anchor": cold["cached_anchor"].detach().cpu(),
                "confidence_in": cold["confidence"].detach().cpu(),
            },
            "outputs": dict(zip(output_names, outputs)),
        },
        "frame1": {
            "inputs": {
                "img": img.detach().cpu(),
                "projection_mat": projection_mat.detach().cpu(),
                "image_wh": image_wh.detach().cpu(),
                "time_interval": time_interval.detach().cpu(),
                "mask": frame1_inputs[4].detach().cpu(),
                "has_history": frame1_inputs[5].detach().cpu(),
                "T_global_prev": frame1_inputs[6].detach().cpu(),
                "T_global_inv_cur": frame1_inputs[7].detach().cpu(),
                "cached_feature": state1["cached_feature"],
                "cached_anchor": state1["cached_anchor"],
                "confidence_in": state1["confidence"],
            },
            "outputs": dict(zip(output_names, outputs1)),
        },
    }
    ref_path = args.output.parent / "det_head_temporal_export_ref.pt"
    torch.save(reference, ref_path)
    print(f"Saved export-friendly PyTorch reference: {ref_path}")


if __name__ == "__main__":
    main()
