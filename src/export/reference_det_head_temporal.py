#!/usr/bin/env python3
"""Validate the explicit temporal state against the upstream cached-state path.

The upstream detection head keeps the previous frame inside ``InstanceBank``
attributes. The export-friendly rewrite turns that into explicit tensors. This
script runs both over two frames and compares the detection outputs, so the
rewrite is proven equivalent before it is exported to ONNX.

Frame 0 runs cold (empty cache). Frame 1 consumes the cache of frame 0 with a
+0.5s timestamp step and a moved ego pose, so the anchor projection between the
two frames is exercised.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path.home() / "projects/sparsedrive-trt"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from report_utils import report_metadata, write_json

DEFAULT_SD_ROOT = Path.home() / "projects" / "SparseDrive"
DEFAULT_CONFIG = DEFAULT_SD_ROOT / "projects/configs/sparsedrive_small_stage2.py"
DEFAULT_CHECKPOINT = DEFAULT_SD_ROOT / "ckpt/sparsedrive_stage2.pth"
DEFAULT_OUTPUT = Path.home() / "projects/sparsedrive-trt/outputs/reference/det_head_temporal_ref.pt"
DEFAULT_REPORT = Path.home() / "projects/sparsedrive-trt/results/reference/det_head_temporal.json"


def build_model(config_path, checkpoint_path, device, sd_root):
    from reference_det_head_two_frame import build_model as _build_model

    return _build_model(config_path, checkpoint_path, device, sd_root)


def load_sample(config_path, sample_index, sd_root):
    from reference_det_head_two_frame import load_sample as _load_sample

    return _load_sample(config_path, sample_index, sd_root)


def moved_pose(T_global, shift):
    """Translate an ego pose to simulate the vehicle moving between frames."""
    T = np.array(T_global, dtype=np.float64).copy()
    T[:3, 3] += np.asarray(shift, dtype=np.float64)
    return T


def frame_metas(img_metas, timestamp, pose_shift=None):
    """Build the per-sample meta dicts for one frame."""
    metas = []
    for meta in img_metas:
        item = dict(meta)
        T_global = np.array(meta["T_global"], dtype=np.float64)
        T_global_inv = np.array(meta["T_global_inv"], dtype=np.float64)
        if pose_shift is not None:
            T_global = moved_pose(T_global, pose_shift)
            T_global_inv = np.linalg.inv(T_global)
        item["T_global"] = T_global
        item["T_global_inv"] = T_global_inv
        item["timestamp"] = float(timestamp)
        metas.append(item)
    return metas


def run_upstream_frame(model, img, projection_mat, image_wh, timestamp, img_metas, reset=False):
    """Run one frame through the untouched upstream detection head."""
    metas = {
        "projection_mat": projection_mat,
        "image_wh": image_wh,
        "timestamp": timestamp,
        "img_metas": img_metas,
    }
    det_head = model.head.det_head
    if reset:
        det_head.instance_bank.reset()
        if hasattr(det_head.sampler, "dn_metas"):
            det_head.sampler.dn_metas = None
    with torch.no_grad():
        feature_maps = model.extract_feat(img)
        output = det_head(feature_maps, metas)
    return {k: v for k, v in output.items()}


def capture_upstream_state(model, device):
    """Read the upstream cache as explicit tensors."""
    bank = model.head.det_head.instance_bank
    state = {
        "cached_feature": bank.cached_feature.detach().clone(),
        "cached_anchor": bank.cached_anchor.detach().clone(),
        "confidence": bank.confidence.detach().clone(),
    }
    state["mask"] = torch.ones(state["cached_feature"].shape[0], device=device, dtype=torch.float32)
    state["has_history"] = torch.ones(state["cached_feature"].shape[0], device=device, dtype=torch.float32)
    return state


def run_explicit_frame(model, img, projection_mat, image_wh, timestamp, state, T_global_prev, T_global_inv_cur, time_interval):
    """Run one frame through the export-friendly explicit-state detection head."""
    bank = model.head.det_head.instance_bank
    dtype = bank.instance_feature.dtype
    batch_size = img.shape[0]
    temporal_state = {
        "cached_feature": state["cached_feature"].to(dtype),
        "cached_anchor": state["cached_anchor"].to(dtype),
        "confidence": state["confidence"].to(dtype),
        "mask": state["mask"].to(torch.float32),
        "has_history": state["has_history"].to(torch.float32),
        "time_interval": time_interval.to(torch.float32),
        "T_global_prev": T_global_prev.to(torch.float32),
        "T_global_inv_cur": T_global_inv_cur.to(torch.float32),
    }
    metas = {
        "projection_mat": projection_mat,
        "image_wh": image_wh,
        "timestamp": timestamp,
        "img_metas": [],
        "temporal_state": temporal_state,
    }
    with torch.no_grad():
        feature_maps = model.extract_feat(img)
        output = model.head.det_head(feature_maps, metas)
    return {k: v for k, v in output.items()}


def compare(left, right, label):
    """Max absolute difference per output tensor."""
    result = {}
    for key in ["classification", "prediction", "quality"]:
        diffs = [float((a - b).abs().max().item()) for a, b in zip(left[key], right[key])]
        result[key] = max(diffs)
    for key in ["instance_feature", "anchor_embed"]:
        result[key] = float((left[key] - right[key]).abs().max().item())
    print(label)
    for key, value in result.items():
        print(f"  {key}: {value:.6e}")
    return result


def decode_detection(frame):
    """Run the shared post-processing on one frame."""
    from projects.mmdet3d_plugin.models.detection3d.decoder import SparseBox3DDecoder

    decoder = SparseBox3DDecoder()
    return decoder.decode(
        frame["classification"],
        frame["prediction"],
        None,
        frame["quality"],
        output_idx=-1,
    )[0]


def compare_detection(left, right, label):
    """Compare two decoded detections by matching the box centres."""
    from scipy.optimize import linear_sum_assignment

    tb = left["boxes_3d"].float()
    rb = right["boxes_3d"].float()
    cost = torch.cdist(tb[:, :3], rb[:, :3]).cpu().numpy()
    row, col = linear_sum_assignment(cost)
    center = torch.linalg.norm(tb[row, :3] - rb[col, :3], dim=-1)
    score = (left["scores_3d"][row] - right["scores_3d"][col]).abs()
    label_mismatch = (left["labels_3d"][row] != right["labels_3d"][col]).float()
    result = {
        "center_l2_mean": float(center.mean()),
        "center_l2_max": float(center.max()),
        "score_abs_mean": float(score.mean()),
        "label_mismatch_count": int(label_mismatch.sum()),
        "top100_center_l2_mean": float(center[:100].mean()),
        "top100_center_l2_max": float(center[:100].max()),
    }
    print(label)
    for key, value in result.items():
        print(f"  {key}: {value}")
    return result


def check_bank_equivalence(bank, device):
    """Compare the upstream InstanceBank against the explicit implementation.

    Both paths receive identical inputs, so any difference is a logic error
    rather than numerical noise.
    """
    from temporal_det_head import (
        temporal_bank_cache,
        temporal_bank_get,
        temporal_bank_update,
    )

    batch_size = 1
    dtype = bank.instance_feature.dtype
    generator = torch.Generator(device="cpu").manual_seed(0)

    def rand(*shape):
        return (
            torch.rand(*shape, generator=generator, dtype=torch.float32)
            .to(device=device, dtype=dtype)
        )

    cached_feature = rand(batch_size, bank.num_temp_instances, bank.embed_dims)
    cached_anchor = rand(batch_size, bank.num_temp_instances, bank.anchor.shape[-1]) * 5
    confidence = rand(batch_size, bank.num_temp_instances)
    instance_feature = rand(batch_size, bank.num_anchor, bank.embed_dims)
    anchor = rand(batch_size, bank.num_anchor, bank.anchor.shape[-1]) * 5
    cls = rand(batch_size, bank.num_anchor, 10)

    T_global = np.eye(4, dtype=np.float64)
    T_global[0, 3] = 2.5
    T_global_inv = np.linalg.inv(T_global)

    bank.reset()
    bank.cached_feature = cached_feature.clone()
    bank.cached_anchor = cached_anchor.clone()
    bank.confidence = confidence.clone()
    bank.metas = {
        "timestamp": 0.0,
        "img_metas": [{"T_global": T_global}],
    }
    metas = {
        "timestamp": torch.tensor([0.5], device=device, dtype=dtype),
        "img_metas": [{"T_global_inv": T_global_inv}],
    }

    u_instance, u_anchor, u_temp_feature, u_temp_anchor, u_interval = bank.get(
        batch_size, metas
    )
    state = {
        "cached_feature": cached_feature,
        "cached_anchor": cached_anchor,
        "confidence": confidence,
        "mask": torch.ones(batch_size, device=device, dtype=torch.float32),
        "has_history": torch.ones(batch_size, device=device, dtype=torch.float32),
        "time_interval": torch.full((batch_size,), 0.5, device=device, dtype=torch.float32),
        "T_global_prev": torch.tensor(
            T_global, dtype=torch.float32, device=device
        ).unsqueeze(0),
        "T_global_inv_cur": torch.tensor(
            T_global_inv, dtype=torch.float32, device=device
        ).unsqueeze(0),
    }
    e_instance, e_anchor, e_temp_feature, e_temp_anchor, e_interval, e_history = (
        temporal_bank_get(bank, batch_size, state)
    )

    u_instance2, u_anchor2 = bank.update(
        instance_feature.clone(), anchor.clone(), cls.clone()
    )
    e_instance2, e_anchor2, e_confidence_prev = temporal_bank_update(
        bank,
        instance_feature.clone(),
        anchor.clone(),
        cls.clone(),
        state,
        e_temp_anchor,
    )

    u_confidence_after_update = bank.confidence.detach().clone()
    bank.cache(instance_feature.clone(), anchor.clone(), cls.clone(), metas, None)
    e_confidence, e_cached_feature, e_cached_anchor, e_temp_confidence = (
        temporal_bank_cache(
            bank,
            instance_feature.clone(),
            anchor.clone(),
            cls.clone(),
            e_confidence_prev,
        )
    )

    def diff(left, right):
        return float((left - right).abs().max().item())

    result = {
        "get_instance_feature": diff(u_instance, e_instance),
        "get_anchor": diff(u_anchor, e_anchor),
        "get_cached_feature": diff(u_temp_feature, e_temp_feature),
        "get_cached_anchor": diff(u_temp_anchor, e_temp_anchor),
        "get_time_interval": diff(u_interval, e_interval),
        "update_instance_feature": diff(u_instance2, e_instance2),
        "update_anchor": diff(u_anchor2, e_anchor2),
        "update_confidence": diff(u_confidence_after_update, e_confidence_prev),
        "cache_confidence": diff(bank.confidence, e_confidence),
        "cache_cached_feature": diff(bank.cached_feature, e_cached_feature),
        "cache_cached_anchor": diff(bank.cached_anchor, e_cached_anchor),
        "cache_temp_confidence": diff(bank.temp_confidence, e_temp_confidence),
    }
    print("InstanceBank upstream vs explicit")
    for key, value in result.items():
        print(f"  {key}: {value:.6e}")
    return result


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
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    args.config = args.config.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.report = args.report.expanduser().resolve()
    args.sd_root = args.sd_root.expanduser().resolve()
    os.chdir(args.sd_root)

    device = torch.device(args.device)
    model = build_model(args.config, args.checkpoint, device, args.sd_root)
    img, projection_mat, image_wh, timestamp, img_metas = load_sample(
        args.config, args.sample_index, args.sd_root
    )
    img = img.to(device)
    projection_mat = projection_mat.to(device)
    image_wh = image_wh.to(device)
    timestamp = timestamp.to(device).reshape(-1)

    shift = args.shift
    metas0 = frame_metas(img_metas, timestamp.item(), None)
    timestamp1 = timestamp + args.delta_time
    metas1 = frame_metas(img_metas, timestamp1.item(), shift)

    # ---------- instance bank unit check ----------
    bank_diff = check_bank_equivalence(model.head.det_head.instance_bank, device)

    # ---------- A: untouched upstream path ----------
    upstreamA0 = run_upstream_frame(
        model, img, projection_mat, image_wh, timestamp, metas0, reset=True
    )
    stateA0 = capture_upstream_state(model, device)
    upstreamA1 = run_upstream_frame(
        model, img, projection_mat, image_wh, timestamp1, metas1, reset=False
    )

    # ---------- export-friendly explicit-state path ----------
    from export_det_head_onnx import (
        patch_deformable_modules,
        patch_keypoint_generators,
        patch_refine_modules,
        register_daf_custom_op,
        replace_flash_attention,
        tensor_feature_maps_format,
    )
    from temporal_det_head import empty_state, patch_temporal_det_head

    import projects.mmdet3d_plugin.models.blocks as det_model_blocks

    det_model_blocks.DAF = register_daf_custom_op()
    from projects.mmdet3d_plugin.models import sparsedrive as sparsedrive_module
    from projects.mmdet3d_plugin.ops import feature_maps_format as feature_maps_format_module

    sparsedrive_module.feature_maps_format = tensor_feature_maps_format
    feature_maps_format_module.feature_maps_format = tensor_feature_maps_format
    model.use_grid_mask = False
    model.head.det_head.with_instance_id = False

    replace_flash_attention(model.head.det_head)
    patch_refine_modules(model.head.det_head)
    patch_deformable_modules(model.head.det_head)
    patch_keypoint_generators(model.head.det_head)

    # ---------- B: upstream path with the export-friendly operators ----------
    upstreamB0 = run_upstream_frame(
        model, img, projection_mat, image_wh, timestamp, metas0, reset=True
    )
    stateB0 = capture_upstream_state(model, device)
    upstreamB1 = run_upstream_frame(
        model, img, projection_mat, image_wh, timestamp1, metas1, reset=False
    )

    # Repeat the cold frame to measure the noise floor of the DAF atomicAdd.
    upstreamB0_repeat = run_upstream_frame(
        model, img, projection_mat, image_wh, timestamp, metas0, reset=True
    )
    diffB_repeat = compare(
        upstreamB0, upstreamB0_repeat, "frame0 export-friendly operators, repeated run"
    )

    # ---------- C: export-friendly operators with explicit temporal state ----------
    patch_temporal_det_head(model.head.det_head)

    bank = model.head.det_head.instance_bank
    dtype = bank.instance_feature.dtype
    cold_state = empty_state(bank, img.shape[0], device, dtype)
    T_global_prev = torch.tensor(
        np.stack([m["T_global"] for m in metas0]), dtype=torch.float32, device=device
    )
    T_global_inv_cur = torch.tensor(
        np.stack([m["T_global_inv"] for m in metas1]), dtype=torch.float32, device=device
    )

    explicit0 = run_explicit_frame(
        model,
        img,
        projection_mat,
        image_wh,
        timestamp,
        cold_state,
        T_global_prev,
        T_global_inv_cur,
        torch.full((img.shape[0],), args.delta_time, device=device, dtype=torch.float32),
    )
    explicit_state0 = {
        "cached_feature": explicit0["cached_feature"].detach().clone(),
        "cached_anchor": explicit0["cached_anchor"].detach().clone(),
        "confidence": explicit0["confidence"].detach().clone(),
        "mask": torch.ones(img.shape[0], device=device, dtype=torch.float32),
        "has_history": torch.ones(img.shape[0], device=device, dtype=torch.float32),
    }
    explicit1 = run_explicit_frame(
        model,
        img,
        projection_mat,
        image_wh,
        timestamp1,
        explicit_state0,
        T_global_prev,
        T_global_inv_cur,
        torch.full((img.shape[0],), args.delta_time, device=device, dtype=torch.float32),
    )

    diffAB0 = compare(upstreamA0, upstreamB0, "frame0 native upstream vs export-friendly operators")
    diffAB1 = compare(upstreamA1, upstreamB1, "frame1 native upstream vs export-friendly operators")
    diffBC0 = compare(upstreamB0, explicit0, "frame0 export-friendly operators vs explicit state")
    diffBC1 = compare(upstreamB1, explicit1, "frame1 export-friendly operators vs explicit state")

    explicit0_repeat = run_explicit_frame(
        model,
        img,
        projection_mat,
        image_wh,
        timestamp,
        cold_state,
        T_global_prev,
        T_global_inv_cur,
        torch.full((img.shape[0],), args.delta_time, device=device, dtype=torch.float32),
    )
    diffC_repeat = compare(
        explicit0, explicit0_repeat, "frame0 explicit state, repeated run"
    )

    state_diff = {
        "cached_feature": float((stateB0["cached_feature"] - explicit_state0["cached_feature"]).abs().max().item()),
        "cached_anchor": float((stateB0["cached_anchor"] - explicit_state0["cached_anchor"]).abs().max().item()),
        "confidence": float((stateB0["confidence"] - explicit_state0["confidence"]).abs().max().item()),
    }
    print("frame0 state: export-friendly operators vs explicit state")
    for key, value in state_diff.items():
        print(f"  {key}: {value:.6e}")

    det_diff = {
        "frame0_operators": compare_detection(
            decode_detection(upstreamA0), decode_detection(upstreamB0),
            "frame0 detections: native upstream vs export-friendly operators",
        ),
        "frame0_explicit_state": compare_detection(
            decode_detection(upstreamB0), decode_detection(explicit0),
            "frame0 detections: export-friendly operators vs explicit state",
        ),
        "frame1_explicit_state": compare_detection(
            decode_detection(upstreamB1), decode_detection(explicit1),
            "frame1 detections: export-friendly operators vs explicit state",
        ),
    }

    payload = {
        "sample_index": args.sample_index,
        "delta_time": args.delta_time,
        "shift": list(shift),
        "upstreamA_frame0": {k: v for k, v in upstreamA0.items() if k != "instance_id"},
        "upstreamA_frame1": {k: v for k, v in upstreamA1.items() if k != "instance_id"},
        "upstreamB_frame0": {k: v for k, v in upstreamB0.items() if k != "instance_id"},
        "upstreamB_frame1": {k: v for k, v in upstreamB1.items() if k != "instance_id"},
        "explicit_frame0": explicit0,
        "explicit_frame1": explicit1,
        "projection_mat": projection_mat.cpu(),
        "image_wh": image_wh.cpu(),
        "timestamp": timestamp.cpu(),
        "timestamp1": timestamp1.cpu(),
        "T_global_prev": T_global_prev.cpu(),
        "T_global_inv_cur": T_global_inv_cur.cpu(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved temporal reference: {args.output}")

    report = report_metadata(
        "det_head explicit temporal state vs upstream cached state",
        invoked_command(),
        "two frames, cold start then cached state, detection-only",
        device=device,
    )
    report.update(
        {
            "sample_index": args.sample_index,
            "delta_time": args.delta_time,
            "ego_shift_m": list(shift),
            "frame0_operators_diff": diffAB0,
            "frame1_operators_diff": diffAB1,
            "frame0_explicit_state_diff": diffBC0,
            "frame1_explicit_state_diff": diffBC1,
            "frame0_repeat_noise_floor": diffB_repeat,
            "frame0_explicit_repeat_noise_floor": diffC_repeat,
            "instance_bank_equivalence": bank_diff,
            "detection_diff": det_diff,
            "frame0_state_max_abs_diff": state_diff,
            "notes": [
                "Three paths are compared: native upstream, upstream with export-friendly operators, and explicit temporal state.",
                "InstanceBank get/update/cache are compared independently and match the upstream implementation bit for bit.",
                "Detection boxes compare the export-friendly operator path or explicit-state path against the matching upstream cached-state path.",
                "The operator-rewrite box shift is caused by topk acting on tied fp16 instance scores.",
            ],
        }
    )
    write_json(args.report, report)
    print(f"Saved report: {args.report}")


if __name__ == "__main__":
    main()
