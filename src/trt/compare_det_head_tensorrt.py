#!/usr/bin/env python3
"""Compare final detection results between the TensorRT engine and PyTorch.

Both paths use the same detection-only contract (instance_id=None) and the
same SparseBox3DDecoder post-processing.
"""

import argparse
import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import torch
import tensorrt as trt

ROOT = Path.home() / "projects/sparsedrive-trt"
SD_ROOT = Path.home() / "projects/SparseDrive"
PLUGIN = ROOT / "outputs/trt/libdeformable_aggregation_plugin.so"
ENGINE = ROOT / "outputs/trt/det_head_single_frame_fp32.engine"
REFERENCE = ROOT / "outputs/onnx/det_head_single_frame_export_ref.pt"

sys.path.insert(0, str(ROOT / "src/export"))
sys.path.insert(0, str(SD_ROOT))


def decode(raw):
    from projects.mmdet3d_plugin.models.detection3d.decoder import SparseBox3DDecoder

    decoder = SparseBox3DDecoder()
    cls = raw["classification"]
    box = raw["prediction"]
    quality = raw["quality"]
    if not isinstance(cls, (list, tuple)):
        cls, box, quality = [cls], [box], [quality]
    return decoder.decode(cls, box, None, quality, output_idx=-1)[0]


def run_engine(engine_path, img, projection_mat, image_wh):
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context = engine.create_execution_context()
    names = [engine.get_binding_name(i) for i in range(engine.num_bindings)]
    tensors = {}
    for i, name in enumerate(names):
        shape = tuple(engine.get_binding_shape(i))
        dtype = trt.nptype(engine.get_binding_dtype(i))
        if engine.binding_is_input(i):
            if name == "img":
                tensor = img
            elif name == "projection_mat":
                tensor = projection_mat
            elif name == "image_wh":
                tensor = image_wh
            else:
                raise KeyError(name)
            expected = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            tensors[name] = tensor.to(expected).contiguous()
        else:
            tensors[name] = torch.empty(shape, dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    bindings = [tensors[n].data_ptr() for n in names]
    if not context.execute_async_v2(bindings, stream):
        raise RuntimeError("execute failed")
    torch.cuda.current_stream().synchronize()
    return {
        "classification": tensors["classification"].detach().cpu().float(),
        "prediction": tensors["prediction"].detach().cpu().float(),
        "quality": tensors["quality"].detach().cpu().float(),
        "instance_feature": tensors["instance_feature"].detach().cpu().float(),
        "anchor_embed": tensors["anchor_embed"].detach().cpu().float(),
    }


def compare_detection(torch_det, trt_det):
    from scipy.optimize import linear_sum_assignment

    tb = torch_det["boxes_3d"].float()
    rb = trt_det["boxes_3d"].float()
    ts = torch_det["scores_3d"].float()
    rs = trt_det["scores_3d"].float()
    tl = torch_det["labels_3d"].long()
    rl = trt_det["labels_3d"].long()

    cost = torch.cdist(tb[:, :3], rb[:, :3]).numpy()
    row, col = linear_sum_assignment(cost)
    center = torch.linalg.norm(tb[row, :3] - rb[col, :3], dim=-1)
    size = (tb[row, 3:6] - rb[col, 3:6]).abs() / tb[row, 3:6].clamp(min=1e-6)
    yaw = torch.remainder(tb[row, 6] - rb[col, 6] + np.pi, 2 * np.pi) - np.pi
    score = (ts[row] - rs[col]).abs()
    label = (tl[row] != rl[col]).float()
    return {
        "center_l2_mean": float(center.mean()),
        "center_l2_max": float(center.max()),
        "size_rel_mean": float(size.mean()),
        "size_rel_max": float(size.max()),
        "yaw_abs_mean": float(yaw.abs().mean()),
        "yaw_abs_max": float(yaw.abs().max()),
        "score_abs_mean": float(score.mean()),
        "score_abs_max": float(score.max()),
        "label_mismatch_count": int(label.sum()),
        "label_mismatch_ratio": float(label.mean()),
        "top100_center_l2_mean": float(center[:100].mean()),
        "top100_center_l2_max": float(center[:100].max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=SD_ROOT / "projects/configs/sparsedrive_small_stage2.py")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    args = parser.parse_args()

    os.chdir(SD_ROOT)
    ctypes.CDLL(str(PLUGIN))

    from export_det_head_onnx import load_sample

    img, timestamp, projection_mat, image_wh = load_sample(args.config, args.sample_index, SD_ROOT)
    img = img.cuda()
    trt_raw = run_engine(args.engine, img, projection_mat.cuda(), image_wh.cuda())

    reference = torch.load(REFERENCE, map_location="cpu")
    torch_raw = {
        "classification": reference["classification"],
        "prediction": reference["prediction"],
        "quality": reference["quality"],
    }
    torch_det = decode(torch_raw)
    trt_det = decode(trt_raw)

    print("TensorRT final detection vs PyTorch final detection:")
    for key, value in compare_detection(torch_det, trt_det).items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()