#!/usr/bin/env python3
"""Isolated verification of the TensorRT DeformableAggregation plugin.

Builds a one-node TensorRT engine that contains only the custom op and compares
it against the upstream PyTorch CUDA extension on identical inputs.
"""

import argparse
import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import tensorrt as trt

ROOT = Path.home() / "projects/sparsedrive-trt"
SD_ROOT = Path.home() / "projects/SparseDrive"
PLUGIN = ROOT / "outputs/trt/libdeformable_aggregation_plugin.so"
ONNX = ROOT / "outputs/onnx/daf_plugin_isolated.onnx"
ENGINE = ROOT / "outputs/trt/daf_plugin_isolated.engine"

sys.path.insert(0, str(ROOT / "src/export"))
sys.path.insert(0, str(ROOT / "src/trt"))
sys.path.insert(0, str(SD_ROOT))


class CapturingOp:
    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def __call__(self, *args):
        self.calls.append(tuple(a.detach().clone() for a in args))
        return self.inner(*args)


class DAFOnly(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, mc_ms_feat, spatial_shape, scale_start_index, sampling_location, weights):
        return self.op(mc_ms_feat, spatial_shape, scale_start_index, sampling_location, weights)


def build_engine(onnx_path, engine_path):
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            print(parser.get_error(i).desc())
        raise RuntimeError("parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
    config.clear_flag(trt.BuilderFlag.TF32)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("engine build failed")
    engine_path.write_bytes(serialized)
    print(f"engine: {engine_path} ({serialized.nbytes / 1024 / 1024:.2f} MiB)")


def run_engine(engine_path, inputs):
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
            tensor = inputs[name]
            # The engine binding dtype is authoritative: TensorRT casts the
            # int64 ONNX metadata down to int32 for the plugin.
            expected = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            if tensor.dtype != expected:
                tensor = tensor.to(expected)
            tensors[name] = tensor.contiguous()
        else:
            tensors[name] = torch.empty(shape, dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    bindings = [tensors[n].data_ptr() for n in names]
    if not context.execute_async_v2(bindings, stream):
        raise RuntimeError("execute failed")
    torch.cuda.current_stream().synchronize()
    return {n: tensors[n].detach().cpu().float() for n in names if not engine.binding_is_input(names.index(n))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=SD_ROOT / "projects/configs/sparsedrive_small_stage2.py")
    parser.add_argument("--sample-index", type=int, default=0)
    args = parser.parse_args()

    os.chdir(SD_ROOT)
    ctypes.CDLL(str(PLUGIN))

    from export_det_head_onnx import (
        build_model,
        load_sample,
        patch_deformable_modules,
        patch_empty_instance_bank,
        patch_keypoint_generators,
        patch_refine_modules,
        register_daf_custom_op,
        replace_flash_attention,
        tensor_feature_maps_format,
    )
    import projects.mmdet3d_plugin.models.blocks as det_model_blocks
    import projects.mmdet3d_plugin.models.sparsedrive as sparsedrive_module
    from projects.mmdet3d_plugin.ops import feature_maps_format as feature_maps_format_module
    from projects.mmdet3d_plugin.ops.deformable_aggregation import DeformableAggregationFunction

    daf_op = register_daf_custom_op()
    det_model_blocks.DAF = daf_op
    sparsedrive_module.feature_maps_format = tensor_feature_maps_format
    feature_maps_format_module.feature_maps_format = tensor_feature_maps_format

    model = build_model(args.config, Path("ckpt/sparsedrive_stage2.pth"), torch.device("cuda:0"), SD_ROOT)
    model.use_grid_mask = False
    replace_flash_attention(model.head.det_head)
    patch_refine_modules(model.head.det_head)
    patch_deformable_modules(model.head.det_head)
    patch_keypoint_generators(model.head.det_head)
    patch_empty_instance_bank(model.head.det_head)
    model.head.det_head.with_instance_id = False

    img, timestamp, projection_mat, image_wh = load_sample(args.config, args.sample_index, SD_ROOT)
    img = img.cuda()
    metas = {
        "projection_mat": projection_mat.cuda(),
        "image_wh": image_wh.cuda(),
        "timestamp": timestamp.cuda(),
        "img_metas": [],
    }

    recorder = CapturingOp(daf_op)
    det_model_blocks.DAF = recorder
    det_head = model.head.det_head
    det_head.instance_bank.reset()
    with torch.no_grad():
        feature_maps = model.extract_feat(img)
        det_head(feature_maps, metas)

    print(f"captured {len(recorder.calls)} DAF calls")
    args_tuple = recorder.calls[0]
    for i, t in enumerate(args_tuple):
        print(f"  input {i}: shape={tuple(t.shape)} dtype={t.dtype}")

    with torch.no_grad():
        torch_output = DeformableAggregationFunction.apply(*args_tuple).detach().cpu().float()
    print(f"pytorch DAF output: {tuple(torch_output.shape)}")

    wrapper = DAFOnly(daf_op).cuda().eval()
    ONNX.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            args_tuple,
            str(ONNX),
            export_params=False,
            opset_version=17,
            do_constant_folding=True,
            input_names=["mc_ms_feat", "spatial_shape", "scale_start_index", "sampling_location", "weights"],
            output_names=["aggregated_feature"],
            custom_opsets={"sparsedrive": 1},
        )
    print(f"onnx: {ONNX}")

    build_engine(ONNX, ENGINE)

    named = {
        "mc_ms_feat": args_tuple[0].contiguous(),
        "spatial_shape": args_tuple[1].contiguous(),
        "scale_start_index": args_tuple[2].contiguous(),
        "sampling_location": args_tuple[3].contiguous(),
        "weights": args_tuple[4].contiguous(),
    }
    out = run_engine(ENGINE, named)
    trt_output = out["aggregated_feature"]
    diff = (trt_output - torch_output).abs()
    print(f"TRT plugin vs PyTorch ext: max_abs_diff={diff.max().item():.6e} mean_abs_diff={diff.mean().item():.6e}")


if __name__ == "__main__":
    main()