#!/usr/bin/env python3
"""Inspect the exported ONNX with TensorRT and report parser errors."""

import argparse
from pathlib import Path

import tensorrt as trt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, default=Path.home() / "projects/sparsedrive-trt/outputs/onnx/det_head_single_frame.onnx")
    args = parser.parse_args()
    args.onnx = args.onnx.expanduser().resolve()

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    onnx_parser = trt.OnnxParser(network, logger)
    ok = onnx_parser.parse_from_file(str(args.onnx))
    print("onnx:", args.onnx)
    print("parse_ok:", ok)
    for i in range(onnx_parser.num_errors):
        error = onnx_parser.get_error(i)
        print(f"error[{i}]: {error.desc()}")


if __name__ == "__main__":
    main()