#!/usr/bin/env python3
"""Build a single-frame PyTorch reference for SparseDrive det_head.

Only the detection path is executed:
    img -> extract_feat -> det_head
map_head, motion_plan_head, and post-processing are intentionally skipped.
"""

import argparse
import os
import sys
from pathlib import Path

import torch


DEFAULT_SD_ROOT = Path.home() / "projects" / "SparseDrive"
DEFAULT_CONFIG = DEFAULT_SD_ROOT / "projects/configs/sparsedrive_small_stage2.py"
DEFAULT_CHECKPOINT = DEFAULT_SD_ROOT / "ckpt/sparsedrive_stage2.pth"
DEFAULT_OUTPUT = Path.home() / "projects" / "sparsedrive-trt" / "outputs" / "reference" / "det_head_ref.pt"


def unwrap_data_container(value):
    if hasattr(value, "data"):
        value = value.data
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return value[0]
    return value


def load_sample(config_path: Path, sample_index: int, sd_root: Path):
    sys.path.insert(0, str(sd_root))
    from mmcv import Config
    from mmdet.datasets import build_dataset
    from mmcv.parallel import collate
    import importlib

    importlib.import_module("projects.mmdet3d_plugin")
    cfg = Config.fromfile(str(config_path))
    dataset = build_dataset(cfg.data.test)
    item = dataset[sample_index]
    data = collate([item])

    img = unwrap_data_container(data["img"])
    timestamp = data["timestamp"]
    projection_mat = data["projection_mat"]
    image_wh = data["image_wh"]
    return img, timestamp, projection_mat, image_wh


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
    model = model.to(device).eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sd-root", type=Path, default=DEFAULT_SD_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.chdir(args.sd_root)
    device = torch.device(args.device)
    img, timestamp, projection_mat, image_wh = load_sample(args.config, args.sample_index, args.sd_root)
    img = img.to(device)
    timestamp = timestamp.to(device)
    projection_mat = projection_mat.to(device)
    image_wh = image_wh.to(device)

    model = build_model(args.config, args.checkpoint, device, args.sd_root)
    det_head = model.head.det_head
    det_head.instance_bank.reset()
    if hasattr(det_head.sampler, "dn_metas"):
        det_head.sampler.dn_metas = None

    metas = {
        "projection_mat": projection_mat,
        "image_wh": image_wh,
        "timestamp": timestamp,
        "img_metas": [],
    }

    with torch.no_grad():
        feature_maps = model.extract_feat(img)
        det_output = det_head(feature_maps, metas)

    expected = {
        "classification": (1, 900, 10),
        "prediction": (1, 900, 11),
        "quality": (1, 900, 2),
        "instance_feature": (1, 900, 256),
        "anchor_embed": (1, 900, 256),
        "instance_id": (1, 900),
    }
    actual = {
        "classification": tuple(det_output["classification"][-1].shape),
        "prediction": tuple(det_output["prediction"][-1].shape),
        "quality": tuple(det_output["quality"][-1].shape),
        "instance_feature": tuple(det_output["instance_feature"].shape),
        "anchor_embed": tuple(det_output["anchor_embed"].shape),
        "instance_id": tuple(det_output["instance_id"].shape),
    }
    for key, shape in expected.items():
        if actual[key] != shape:
            raise RuntimeError(f"{key}: expected {shape}, got {actual[key]}")

    output = {
        "sample_index": args.sample_index,
        "classification": [x.detach().cpu() for x in det_output["classification"]],
        "prediction": [x.detach().cpu() for x in det_output["prediction"]],
        "quality": [x.detach().cpu() for x in det_output["quality"]],
        "instance_feature": det_output["instance_feature"].detach().cpu(),
        "anchor_embed": det_output["anchor_embed"].detach().cpu(),
        "instance_id": det_output["instance_id"].detach().cpu(),
        "projection_mat": projection_mat.detach().cpu(),
        "image_wh": image_wh.detach().cpu(),
        "timestamp": timestamp.detach().cpu(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)

    print(f"Saved reference: {args.output}")
    print(f"sample_index: {args.sample_index}")
    for key, shape in actual.items():
        print(f"  {key}: {shape}")


if __name__ == "__main__":
    main()