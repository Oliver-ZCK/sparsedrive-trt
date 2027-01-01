#!/usr/bin/env python3
"""Build a two-frame PyTorch det_head reference for temporal-state work.

Frame 1 uses empty state. Frame 2 reuses the same camera sample with an
artificial +0.5s timestamp increment and consumes the state cached by frame 1.
"""

import argparse
import os
import sys
from pathlib import Path

import torch


DEFAULT_SD_ROOT = Path.home() / "projects" / "SparseDrive"
DEFAULT_CONFIG = DEFAULT_SD_ROOT / "projects/configs/sparsedrive_small_stage2.py"
DEFAULT_CHECKPOINT = DEFAULT_SD_ROOT / "ckpt/sparsedrive_stage2.pth"
DEFAULT_OUTPUT = Path.home() / "projects" / "sparsedrive-trt" / "outputs/reference/det_head_two_frame_ref.pt"


def unwrap(value):
    if hasattr(value, "data"):
        value = value.data
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return value[0]
    return value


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

    def unwrap(value):
        if hasattr(value, "data"):
            value = value.data
        if isinstance(value, (list, tuple)) and len(value) == 1:
            return value[0]
        return value

    img = unwrap(data["img"])
    projection_mat = data["projection_mat"]
    image_wh = data["image_wh"]
    timestamp = data["timestamp"].reshape(1)
    img_metas = unwrap(data["img_metas"])
    if isinstance(img_metas, list) and len(img_metas) == 1 and isinstance(img_metas[0], list):
        img_metas = img_metas[0]
    return img, projection_mat, image_wh, timestamp, img_metas


def run_frame(model, img, projection_mat, image_wh, timestamp, img_metas, reset=False):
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


def state_summary(model):
    bank = model.head.det_head.instance_bank
    return {
        "cached_feature": None if bank.cached_feature is None else tuple(bank.cached_feature.shape),
        "cached_anchor": None if bank.cached_anchor is None else tuple(bank.cached_anchor.shape),
        "confidence": None if bank.confidence is None else tuple(bank.confidence.shape),
        "temp_confidence": None if bank.temp_confidence is None else tuple(bank.temp_confidence.shape),
        "instance_id": None if bank.instance_id is None else tuple(bank.instance_id.shape),
        "mask": None if bank.mask is None else tuple(bank.mask.shape),
        "prev_id": int(bank.prev_id),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sd-root", type=Path, default=DEFAULT_SD_ROOT)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--delta-time", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.config = args.config.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.sd_root = args.sd_root.expanduser().resolve()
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

    frame0 = run_frame(
        model,
        img,
        projection_mat,
        image_wh,
        timestamp,
        img_metas,
        reset=True,
    )
    state0 = state_summary(model)

    timestamp1 = timestamp + args.delta_time
    frame1 = run_frame(
        model,
        img,
        projection_mat,
        image_wh,
        timestamp1,
        img_metas,
        reset=False,
    )
    state1 = state_summary(model)

    output = {
        "sample_index": args.sample_index,
        "delta_time": args.delta_time,
        "frame0": frame0,
        "frame1": frame1,
        "state0": state0,
        "state1": state1,
        "projection_mat": projection_mat.cpu(),
        "image_wh": image_wh.cpu(),
        "timestamp": timestamp.cpu(),
        "timestamp1": timestamp1.cpu(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)

    print(f"Saved two-frame reference: {args.output}")
    print("state0:", state0)
    print("state1:", state1)
    for name, frame in [("frame0", frame0), ("frame1", frame1)]:
        print(name)
        for key in ["classification", "prediction", "quality"]:
            print(f"  {key}[-1]: {tuple(frame[key][-1].shape)}")
        for key in ["instance_feature", "anchor_embed", "instance_id"]:
            print(f"  {key}: {tuple(frame[key].shape)}")


if __name__ == "__main__":
    main()