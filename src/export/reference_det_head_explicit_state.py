#!/usr/bin/env python3
"""Validate det_head temporal state can be restored from explicit tensors."""

import argparse
import os
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from reference_det_head_two_frame import (
    build_model,
    load_sample,
    run_frame,
    state_summary,
)


DEFAULT_OUTPUT = Path.home() / "projects/sparsedrive-trt/outputs/reference/det_head_explicit_state_ref.pt"


def clone_state(model):
    bank = model.head.det_head.instance_bank
    return {
        "cached_feature": bank.cached_feature.detach().clone(),
        "cached_anchor": bank.cached_anchor.detach().clone(),
        "confidence": bank.confidence.detach().clone(),
        "temp_confidence": bank.temp_confidence.detach().clone(),
        "instance_id": bank.instance_id.detach().clone(),
        "mask": None if bank.mask is None else bank.mask.detach().clone(),
        "prev_id": int(bank.prev_id),
        "metas": bank.metas,
    }


def restore_state(model, state):
    bank = model.head.det_head.instance_bank
    bank.cached_feature = state["cached_feature"].detach().clone()
    bank.cached_anchor = state["cached_anchor"].detach().clone()
    bank.confidence = state["confidence"].detach().clone()
    bank.temp_confidence = state["temp_confidence"].detach().clone()
    bank.instance_id = state["instance_id"].detach().clone()
    bank.mask = None if state["mask"] is None else state["mask"].detach().clone()
    bank.prev_id = int(state["prev_id"])
    bank.metas = state["metas"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path.home() / "projects/SparseDrive/projects/configs/sparsedrive_small_stage2.py")
    parser.add_argument("--checkpoint", type=Path, default=Path.home() / "projects/SparseDrive/ckpt/sparsedrive_stage2.pth")
    parser.add_argument("--sd-root", type=Path, default=Path.home() / "projects/SparseDrive")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--delta-time", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    os.chdir(args.sd_root)

    device = torch.device(args.device)
    model = build_model(args.config, args.checkpoint, device, args.sd_root)
    img, projection_mat, image_wh, timestamp, img_metas = load_sample(
        args.config,
        args.sample_index,
        args.sd_root,
    )
    img = img.to(device)
    projection_mat = projection_mat.to(device)
    image_wh = image_wh.to(device)
    timestamp = timestamp.to(device)
    img_metas = [dict(x) for x in img_metas]
    for meta in img_metas:
        meta["timestamp"] = float(timestamp.item())

    # Frame 0 with empty state.
    frame0 = run_frame(
        model,
        img,
        projection_mat,
        image_wh,
        timestamp,
        img_metas,
        reset=True,
    )
    state0 = clone_state(model)
    state0_summary = state_summary(model)

    # Clean temporal state, restore it explicitly, then run frame 1.
    model.head.det_head.instance_bank.reset()
    restore_state(model, state0)
    explicit_frame1 = run_frame(
        model,
        img,
        projection_mat,
        image_wh,
        timestamp + args.delta_time,
        img_metas,
        reset=False,
    )
    explicit_state1 = clone_state(model)

    # Clean again, restore the same state, then run the natural cached-state path.
    model.head.det_head.instance_bank.reset()
    restore_state(model, state0)
    natural_frame1 = run_frame(
        model,
        img,
        projection_mat,
        image_wh,
        timestamp + args.delta_time,
        img_metas,
        reset=False,
    )
    natural_state1 = clone_state(model)

    print("explicit restored state summary:", state_summary(model))
    print("explicit frame1 vs natural frame1:")
    for key in ["classification", "prediction", "quality"]:
        diffs = [
            float((a - b).abs().max().item())
            for a, b in zip(explicit_frame1[key], natural_frame1[key])
        ]
        print(f"  {key}: {max(diffs)}")
    for key in ["instance_feature", "anchor_embed"]:
        print(f"  {key}: {(explicit_frame1[key] - natural_frame1[key]).abs().max().item()}")
    print(f"  instance_id_equal: {torch.equal(explicit_frame1['instance_id'], natural_frame1['instance_id'])}")

    print("explicit state1 vs natural state1 shapes:")
    for key in explicit_state1:
        if key == "metas" or key == "prev_id":
            continue
        print(f"  {key}: {tuple(explicit_state1[key].shape)} vs {tuple(natural_state1[key].shape)}")
    print(f"  prev_id: {explicit_state1['prev_id']} vs {natural_state1['prev_id']}")

    output = {
        "sample_index": args.sample_index,
        "delta_time": args.delta_time,
        "frame0": frame0,
        "explicit_frame1": explicit_frame1,
        "natural_frame1": natural_frame1,
        "explicit_state1": explicit_state1,
        "natural_state1": natural_state1,
        "projection_mat": projection_mat.cpu(),
        "image_wh": image_wh.cpu(),
        "timestamp": timestamp.cpu(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    print(f"Saved explicit-state reference: {args.output}")


if __name__ == "__main__":
    main()