#!/usr/bin/env python3
"""Build and run the single-frame det_head TensorRT engine."""

import argparse
import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch


ROOT = Path.home() / "projects/sparsedrive-trt"
SD_ROOT = Path.home() / "projects/SparseDrive"
PLUGIN = ROOT / "outputs/trt/libdeformable_aggregation_plugin.so"
ONNX = ROOT / "outputs/onnx/det_head_single_frame.onnx"
ENGINE = ROOT / "outputs/trt/det_head_single_frame_fp32.engine"
REFERENCE = ROOT / "outputs/onnx/det_head_single_frame_export_ref.pt"


def load_sample(config, sample_index=0):
    sys.path.insert(0, str(ROOT / "src/export"))
    from export_det_head_onnx import load_sample as _load_sample

    img, timestamp, projection_mat, image_wh = _load_sample(config, sample_index, SD_ROOT)
    return img, timestamp, projection_mat, image_wh


def build_engine(onnx_path: Path, engine_path: Path) -> None:
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            print(parser.get_error(i).desc())
        raise RuntimeError("TensorRT ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    engine_path.write_bytes(serialized)
    print(f"engine: {engine_path}")
    print(f"size_mib: {serialized.nbytes / 1024 / 1024:.2f}")


def run_engine(engine_path: Path, img, projection_mat, image_wh, reference_path: Path) -> None:
    logger = trt.Logger(trt.Logger.INFO)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context = engine.create_execution_context()

    binding_names = [engine.get_binding_name(i) for i in range(engine.num_bindings)]
    print("bindings:", binding_names)

    tensors = {}
    for i, name in enumerate(binding_names):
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
                raise KeyError(f"Unexpected input binding: {name}")
            expected = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            tensors[name] = tensor.to(expected).contiguous()
        else:
            tensors[name] = torch.empty(shape, dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype, device="cuda")

    stream = torch.cuda.current_stream().cuda_stream
    bindings = [tensors[name].data_ptr() for name in binding_names]
    if not context.execute_async_v2(bindings, stream):
        raise RuntimeError("TensorRT execute failed")
    torch.cuda.current_stream().synchronize()

    reference = torch.load(reference_path, map_location="cpu")
    mapping = {
        "classification": "classification",
        "prediction": "prediction",
        "quality": "quality",
        "instance_feature": "instance_feature",
        "anchor_embed": "anchor_embed",
    }
    for trt_name, ref_name in mapping.items():
        out = tensors[trt_name].detach().cpu().float()
        ref = reference[ref_name].float()
        diff = (out - ref).abs()
        print(f"{trt_name}: shape={tuple(out.shape)} max_abs_diff={diff.max().item():.6e} mean_abs_diff={diff.mean().item():.6e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=SD_ROOT / "projects/configs/sparsedrive_small_stage2.py")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    os.chdir(SD_ROOT)
    ctypes.CDLL(str(PLUGIN))
    img, timestamp, projection_mat, image_wh = load_sample(args.config, args.sample_index)
    img = img.cuda()
    projection_mat = projection_mat.cuda()
    image_wh = image_wh.cuda()

    if not args.skip_build:
        build_engine(ONNX, ENGINE)
    run_engine(ENGINE, img, projection_mat, image_wh, REFERENCE)


if __name__ == "__main__":
    main()