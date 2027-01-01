#!/usr/bin/env python3
"""Export the ResNet50 + FPN image encoder to ONNX.

This is the first ONNX smoke test: only the shared image encoder is exported.
The detection head, temporal state, DAF, and post-processing are intentionally
out of scope.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn


DEFAULT_SD_ROOT = Path.home() / "projects" / "SparseDrive"
DEFAULT_CONFIG = DEFAULT_SD_ROOT / "projects/configs/sparsedrive_small_stage2.py"
DEFAULT_CHECKPOINT = DEFAULT_SD_ROOT / "ckpt/sparsedrive_stage2.pth"
DEFAULT_OUTPUT = Path.home() / "projects" / "sparsedrive-trt" / "outputs" / "onnx" / "backbone_fpn.onnx"


class BackboneFPN(nn.Module):
    """Wrap ResNet50 + FPN with the same camera flatten/reshape as SparseDrive."""

    def __init__(self, backbone: nn.Module, neck: nn.Module) -> None:
        super().__init__()
        # Keep the upstream checkpoint key names.
        self.img_backbone = backbone
        self.img_neck = neck

    def forward(self, img: torch.Tensor):
        # img: [B, N, 3, H, W]
        batch_size, num_cams = img.shape[:2]
        flat_img = img.flatten(0, 1)
        features = self.img_backbone(flat_img)
        features = list(self.img_neck(features))
        features = [
            feat.reshape(batch_size, num_cams, *feat.shape[1:])
            for feat in features
        ]
        return tuple(features)


def build_encoder(config_path: Path, sd_root: Path) -> nn.Module:
    sys.path.insert(0, str(sd_root))
    from mmcv import Config
    from mmdet.models import build_backbone, build_neck

    cfg = Config.fromfile(str(config_path))
    cfg.model.img_backbone.pretrained = None
    backbone = build_backbone(cfg.model.img_backbone)
    neck = build_neck(cfg.model.img_neck)
    return BackboneFPN(backbone, neck).eval()


def load_encoder_checkpoint(model: nn.Module, checkpoint_path: Path) -> None:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    encoder_state_dict = {
        key: value
        for key, value in state_dict.items()
        if key.startswith("img_backbone.") or key.startswith("img_neck.")
    }
    if not encoder_state_dict:
        raise RuntimeError(f"No img_backbone/img_neck weights found in {checkpoint_path}")

    missing, unexpected = model.load_state_dict(encoder_state_dict, strict=False)
    if missing:
        raise RuntimeError(f"Missing encoder weights: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected encoder weights: {unexpected}")
    print(f"Loaded {len(encoder_state_dict)} encoder tensors from {checkpoint_path}")


def export_onnx(
    model: nn.Module,
    output_path: Path,
    batch_size: int,
    height: int,
    width: int,
    opset: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(batch_size, 6, 3, height, width, dtype=torch.float32)
    input_names = ["img"]
    output_names = [f"fpn_level{i}" for i in range(4)]

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(output_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            keep_initializers_as_inputs=False,
        )

    import onnx

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    inferred = onnx.shape_inference.infer_shapes(onnx_model)

    print(f"ONNX: {output_path}")
    print(f"size: {output_path.stat().st_size / 1024 / 1024:.2f} MiB")
    print("inputs:")
    for value in inferred.graph.input:
        print("  ", value.name, [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim])
    print("outputs:")
    for value in inferred.graph.output:
        print("  ", value.name, [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim])


def check_onnxruntime(
    model: nn.Module,
    output_path: Path,
    batch_size: int,
    height: int,
    width: int,
) -> None:
    import numpy as np
    import onnxruntime as ort

    dummy = torch.randn(batch_size, 6, 3, height, width, dtype=torch.float32)
    with torch.no_grad():
        torch_outputs = [x.numpy() for x in model(dummy)]

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_outputs = session.run(None, {"img": dummy.numpy()})
    ort_outputs = [np.asarray(x) for x in ort_outputs]

    print("ONNX Runtime check:")
    for i, (torch_out, ort_out) in enumerate(zip(torch_outputs, ort_outputs)):
        diff = np.abs(torch_out - ort_out).max()
        print(f"  level {i}: shape={torch_out.shape}, max_abs_diff={diff:.3e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sd-root", type=Path, default=DEFAULT_SD_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=704)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-ort", action="store_true")
    args = parser.parse_args()

    model = build_encoder(args.config, args.sd_root)
    load_encoder_checkpoint(model, args.checkpoint)
    export_onnx(
        model,
        args.output,
        args.batch_size,
        args.height,
        args.width,
        args.opset,
    )
    if not args.skip_ort:
        check_onnxruntime(
            model,
            args.output,
            args.batch_size,
            args.height,
            args.width,
        )


if __name__ == "__main__":
    main()