#!/usr/bin/env python3
"""Compare final detection results after the same topk/decode post-process.

Inputs are the saved PyTorch references:
- original det_head output
- export-friendly det_head output

Both are decoded with instance_id=None so the comparison follows the
detection-only deployment contract (tracking IDs are outside this graph).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


DEFAULT_SD_ROOT = Path.home() / "projects" / "SparseDrive"
DEFAULT_BASELINE = Path.home() / "projects/sparsedrive-trt/outputs/reference/det_head_ref.pt"
DEFAULT_CONVERTED = Path.home() / "projects/sparsedrive-trt/outputs/onnx/det_head_single_frame_export_ref.pt"
DEFAULT_OUTPUT_JSON = Path.home() / "projects/sparsedrive-trt/results/reference/det_head_postprocess_compare.json"
DEFAULT_OUTPUT_LOG = Path.home() / "projects/sparsedrive-trt/results/reference/det_head_postprocess_compare.log"


def load_decoder():
    sys.path.insert(0, str(DEFAULT_SD_ROOT))
    from projects.mmdet3d_plugin.models.detection3d.decoder import SparseBox3DDecoder

    return SparseBox3DDecoder()


def as_last_tensor(value):
    if isinstance(value, (list, tuple)):
        return value[-1]
    return value


def decode_raw_output(raw, decoder):
    cls = as_last_tensor(raw["classification"]).detach().cpu().float()
    box = as_last_tensor(raw["prediction"]).detach().cpu().float()
    quality = as_last_tensor(raw["quality"]).detach().cpu().float()
    # Detection-only contract: no tracking IDs inside the exported graph.
    result = decoder.decode([cls], [box], None, [quality], output_idx=-1)
    return result[0]


def yaw_diff(a, b):
    diff = torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi
    return diff.abs()


def compare_direct(base, conv):
    base_box = base["boxes_3d"].float()
    conv_box = conv["boxes_3d"].float()
    base_score = base["scores_3d"].float()
    conv_score = conv["scores_3d"].float()
    base_label = base["labels_3d"].long()
    conv_label = conv["labels_3d"].long()

    center_l2 = torch.linalg.norm(base_box[:, :3] - conv_box[:, :3], dim=-1)
    size_rel = (base_box[:, 3:6] - conv_box[:, 3:6]).abs() / base_box[:, 3:6].clamp(min=1e-6)
    yaw = yaw_diff(base_box[:, 6], conv_box[:, 6])
    score_diff = (base_score - conv_score).abs()
    label_mismatch = (base_label != conv_label).float()

    return {
        "center_l2_mean": float(center_l2.mean().item()),
        "center_l2_max": float(center_l2.max().item()),
        "size_rel_mean": float(size_rel.mean().item()),
        "size_rel_max": float(size_rel.max().item()),
        "yaw_abs_mean": float(yaw.mean().item()),
        "yaw_abs_max": float(yaw.max().item()),
        "score_abs_mean": float(score_diff.mean().item()),
        "score_abs_max": float(score_diff.max().item()),
        "label_mismatch_count": int(label_mismatch.sum().item()),
        "label_mismatch_ratio": float(label_mismatch.mean().item()),
    }


def compare_matched(base, conv):
    from scipy.optimize import linear_sum_assignment

    base_box = base["boxes_3d"].float()
    conv_box = conv["boxes_3d"].float()
    base_score = base["scores_3d"].float()
    conv_score = conv["scores_3d"].float()
    base_label = base["labels_3d"].long()
    conv_label = conv["labels_3d"].long()

    cost = torch.cdist(base_box[:, :3], conv_box[:, :3]).cpu().numpy()
    row, col = linear_sum_assignment(cost)

    center_l2 = torch.linalg.norm(base_box[row, :3] - conv_box[col, :3], dim=-1)
    size_rel = (base_box[row, 3:6] - conv_box[col, 3:6]).abs() / base_box[row, 3:6].clamp(min=1e-6)
    yaw = yaw_diff(base_box[row, 6], conv_box[col, 6])
    score_diff = (base_score[row] - conv_score[col]).abs()
    label_mismatch = (base_label[row] != conv_label[col]).float()

    return {
        "center_l2_mean": float(center_l2.mean().item()),
        "center_l2_max": float(center_l2.max().item()),
        "size_rel_mean": float(size_rel.mean().item()),
        "size_rel_max": float(size_rel.max().item()),
        "yaw_abs_mean": float(yaw.mean().item()),
        "yaw_abs_max": float(yaw.max().item()),
        "score_abs_mean": float(score_diff.mean().item()),
        "score_abs_max": float(score_diff.max().item()),
        "label_mismatch_count": int(label_mismatch.sum().item()),
        "label_mismatch_ratio": float(label_mismatch.mean().item()),
    }


def compare_top_k(base, conv, k):
    return {
        "direct": compare_direct(
            {key: value[:k] for key, value in base.items()},
            {key: value[:k] for key, value in conv.items()},
        ),
        "matched": compare_matched(
            {key: value[:k] for key, value in base.items()},
            {key: value[:k] for key, value in conv.items()},
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--converted", type=Path, default=DEFAULT_CONVERTED)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-log", type=Path, default=DEFAULT_OUTPUT_LOG)
    args = parser.parse_args()

    baseline_raw = torch.load(args.baseline, map_location="cpu")
    converted_raw = torch.load(args.converted, map_location="cpu")
    decoder = load_decoder()

    baseline = decode_raw_output(baseline_raw, decoder)
    converted = decode_raw_output(converted_raw, decoder)

    comparison = compare_top_k(baseline, converted, k=300)
    top100 = compare_top_k(baseline, converted, k=100)

    summary = {
        "artifact": "det_head post-process comparison",
        "baseline": str(args.baseline),
        "converted": str(args.converted),
        "decoder": "SparseBox3DDecoder(num_output=300, instance_id=None)",
        "baseline_shapes": {
            "boxes_3d": list(baseline["boxes_3d"].shape),
            "scores_3d": list(baseline["scores_3d"].shape),
            "labels_3d": list(baseline["labels_3d"].shape),
        },
        "converted_shapes": {
            "boxes_3d": list(converted["boxes_3d"].shape),
            "scores_3d": list(converted["scores_3d"].shape),
            "labels_3d": list(converted["labels_3d"].shape),
        },
        "top300": comparison,
        "top100": top100,
        "notes": [
            "Both outputs are decoded with instance_id=None to match the detection-only export contract.",
            "Direct comparison is rank-based because the decoder sorts by score.",
            "Matched comparison uses linear assignment on 3D box centers and is invariant to output order.",
            "Residual differences include explicit-MHA numerical differences and DAF atomicAdd jitter.",
        ],
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    log = []
    log.append("Baseline:")
    log.append(f"  {args.baseline}")
    log.append("Converted:")
    log.append(f"  {args.converted}")
    log.append("Decoder:")
    log.append("  SparseBox3DDecoder(num_output=300, instance_id=None)")
    log.append("")
    log.append("Shapes:")
    log.append(f"  baseline boxes_3d: {summary['baseline_shapes']['boxes_3d']}")
    log.append(f"  converted boxes_3d: {summary['converted_shapes']['boxes_3d']}")
    log.append("")
    for name, data in [("top300", comparison), ("top100", top100)]:
        log.append(f"{name} direct:")
        for key, value in data["direct"].items():
            log.append(f"  {key}: {value}")
        log.append(f"{name} matched:")
        for key, value in data["matched"].items():
            log.append(f"  {key}: {value}")
        log.append("")
    with args.output_log.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(log) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()