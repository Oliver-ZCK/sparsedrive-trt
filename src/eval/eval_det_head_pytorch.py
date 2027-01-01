#!/usr/bin/env python3
"""Evaluate the export-friendly PyTorch detection path over the val split.

This is the middle reference between the official PyTorch baseline and the
TensorRT engine: it keeps the upstream cached-state timing but swaps in the
export-friendly operators (explicit MHA, registered DAF custom op). Any metric
drop from the baseline belongs to the operator rewrite; the remainder belongs
to TensorRT.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path.home() / "projects/sparsedrive-trt"
SD_ROOT = Path.home() / "projects/SparseDrive"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from report_utils import invoked_command, report_metadata, write_json
DEFAULT_CONFIG = SD_ROOT / "projects/configs/sparsedrive_small_stage2.py"
DEFAULT_CHECKPOINT = SD_ROOT / "ckpt/sparsedrive_stage2.pth"
REPORT = ROOT / "results/eval_pytorch_det/metrics_summary.json"


def unwrap(value):
    if hasattr(value, "data"):
        value = value.data
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sd-root", type=Path, default=SD_ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "outputs/eval_pytorch_det")
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    args.config = args.config.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.work_dir = args.work_dir.expanduser().resolve()
    args.report = args.report.expanduser().resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.limit and args.report.resolve() == REPORT.resolve():
        raise ValueError("--limit requires --report to avoid overwriting the full-val result")
    os.chdir(args.sd_root)

    sys.path.insert(0, str(args.sd_root))
    from mmcv import Config
    from mmdet.datasets import build_dataset, build_dataloader
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.models import build_detector
    import importlib

    importlib.import_module("projects.mmdet3d_plugin")

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    cfg = Config.fromfile(str(args.config))
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.work_dir = str(args.work_dir)
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=args.workers,
        shuffle=False,
    )

    device = torch.device(args.device)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    wrap_fp16_model(model)
    load_checkpoint(model, str(args.checkpoint), map_location="cpu")
    model = model.to(device).eval()

    sys.path.insert(0, str(ROOT / "src/export"))
    from export_det_head_onnx import (
        patch_deformable_modules,
        patch_keypoint_generators,
        patch_refine_modules,
        register_daf_custom_op,
        replace_flash_attention,
        tensor_feature_maps_format,
    )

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

    from projects.mmdet3d_plugin.models.detection3d.decoder import SparseBox3DDecoder

    decoder = SparseBox3DDecoder()
    det_head = model.head.det_head

    results = []
    started = time.time()
    with torch.no_grad():
        for index, data in enumerate(loader):
            if args.limit and index >= args.limit:
                break

            img = unwrap(data["img"]).to(device)
            projection_mat = unwrap(data["projection_mat"]).to(device)
            image_wh = unwrap(data["image_wh"]).to(device)
            timestamp = unwrap(data["timestamp"]).to(device)
            img_metas = unwrap(data["img_metas"])
            if (
                isinstance(img_metas, list)
                and len(img_metas) == 1
                and isinstance(img_metas[0], list)
            ):
                img_metas = img_metas[0]

            metas = {
                "projection_mat": projection_mat,
                "image_wh": image_wh,
                "timestamp": timestamp,
                "img_metas": img_metas,
            }
            feature_maps = model.extract_feat(img)
            output = det_head(feature_maps, metas)
            decoded = decoder.decode(
                output["classification"],
                output["prediction"],
                None,
                output["quality"],
                output_idx=-1,
            )[0]
            results.append({"img_bbox": decoded})

            if (index + 1) % 500 == 0:
                print(f"{index + 1} frames, {time.time() - started:.1f}s", flush=True)

    print(f"inference done: {len(results)} frames in {time.time() - started:.1f}s")

    if args.limit:
        smoke_report = report_metadata(
            "Detection smoke inference",
            invoked_command(),
            "smoke inference only; nuScenes metric evaluation requires the full val split",
            device="cuda:0",
        )
        smoke_report.update({"frames": len(results), "metrics_skipped": True})
        write_json(args.report, smoke_report)
        print(f"Saved smoke report without metrics: {args.report}")
        return

    eval_mode = dict(cfg.evaluation.eval_mode)
    eval_mode.update(
        {
            "with_det": True,
            "with_tracking": False,
            "with_map": False,
            "with_motion": False,
            "with_planning": False,
        }
    )
    metrics = dataset.evaluate(results, eval_mode, metric="bbox")
    print("metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    metrics = json.loads(json.dumps(metrics))
    metric_keys = ["NDS", "mAP", "mATE", "mASE", "mAOE", "mAVE", "mAAE"]
    detection_metrics = {
        key: float(metrics[key]) if key in ("NDS", "mAP") else round(float(metrics[key]), 4)
        for key in metric_keys
    }

    baseline_path = ROOT / "results/baseline_pytorch.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["detection"]
    comparison = {
        key: {
            "export_friendly_pytorch": detection_metrics[key],
            "pytorch_baseline": baseline[key],
            "delta": detection_metrics[key] - float(baseline[key]),
        }
        for key in metric_keys
    }

    report = report_metadata(
        "Export-friendly PyTorch detection evaluation on nuScenes val",
        invoked_command(),
        "detection task only; upstream cached-state timing with export-friendly operators",
        device=device,
    )
    report.update(
        {
            "frames": len(results),
            "baseline_source": "results/baseline_pytorch.json",
            "detection_metrics": detection_metrics,
            "comparison_with_baseline": comparison,
            "nuscenes_raw": metrics,
        }
    )
    write_json(args.report, report)
    print(f"Saved report: {args.report}")


if __name__ == "__main__":
    main()
