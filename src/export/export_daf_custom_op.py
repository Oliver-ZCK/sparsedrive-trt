#!/usr/bin/env python3
"""Export DeformableAggregation as an ONNX custom op.

This validates the custom-op registration path only. ONNX Runtime execution is
deferred because the pip ONNX Runtime build has no matching custom-op plugin;
the TensorRT plugin belongs to the later DAF plugin milestone.
"""

import argparse
from pathlib import Path

import torch
from torch.library import Library


DEFAULT_OUTPUT = Path.home() / "projects/sparsedrive-trt/outputs/onnx/daf_custom_op.onnx"


def make_fixed_inputs(batch_size=1, num_anchors=900, num_pts=13, num_cams=6, num_levels=4, num_groups=8, embed_dims=256, device="cuda"):
    num_feat = sum(
        (height * width)
        for height, width in [(64, 176), (32, 88), (16, 44), (8, 22)]
    ) * num_cams
    spatial_shape = torch.tensor(
        [[[64, 176], [32, 88], [16, 44], [8, 22]] for _ in range(num_cams)],
        dtype=torch.int64,
        device=device,
    )
    scale_start_index = (spatial_shape[..., 0] * spatial_shape[..., 1]).cumsum(dim=1)
    scale_start_index = scale_start_index - scale_start_index[..., 0:1]
    scale_start_index = scale_start_index.contiguous()
    mc_ms_feat = torch.randn(batch_size, num_feat, embed_dims, device=device) * 0.1
    sampling_location = torch.rand(
        batch_size, num_anchors, num_pts, num_cams, 2, device=device
    )
    weights = torch.softmax(
        torch.randn(
            batch_size,
            num_anchors,
            num_cams,
            num_levels,
            num_pts,
            num_groups,
            device=device,
        ),
        dim=2,
    )
    return mc_ms_feat, spatial_shape, scale_start_index, sampling_location, weights


class DeformableAggregationCustomOp:
    _lib = None
    _symbolic_registered = False

    @classmethod
    def register(cls):
        if cls._lib is None:
            cls._lib = Library("sparsedrive", "DEF")
            cls._lib.define(
                "deformable_aggregation(Tensor mc_ms_feat, Tensor spatial_shape, "
                "Tensor scale_start_index, Tensor sampling_location, "
                "Tensor weights) -> Tensor"
            )
        from projects.mmdet3d_plugin.ops import deformable_aggregation_ext

        def daf_cuda(
            mc_ms_feat,
            spatial_shape,
            scale_start_index,
            sampling_location,
            weights,
        ):
            return deformable_aggregation_ext.deformable_aggregation_forward(
                mc_ms_feat.contiguous().float(),
                spatial_shape.contiguous().int(),
                scale_start_index.contiguous().int(),
                sampling_location.contiguous().float(),
                weights.contiguous().float(),
            )

        cls._lib.impl("deformable_aggregation", daf_cuda, "CUDA")

        if not cls._symbolic_registered:
            def daf_symbolic(
                graph,
                mc_ms_feat,
                spatial_shape,
                scale_start_index,
                sampling_location,
                weights,
            ):
                return graph.op(
                    "sparsedrive::deformable_aggregation",
                    mc_ms_feat,
                    spatial_shape,
                    scale_start_index,
                    sampling_location,
                    weights,
                )

            torch.onnx.register_custom_op_symbolic(
                "sparsedrive::deformable_aggregation",
                daf_symbolic,
                17,
            )
            cls._symbolic_registered = True
        return torch.ops.sparsedrive.deformable_aggregation


class DAFWrapper(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(
        self,
        mc_ms_feat,
        spatial_shape,
        scale_start_index,
        sampling_location,
        weights,
    ):
        return self.op(
            mc_ms_feat,
            spatial_shape,
            scale_start_index,
            sampling_location,
            weights,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    args.output = args.output.expanduser().resolve()
    device = torch.device(args.device)

    sys_path = Path.home() / "projects/SparseDrive"
    import sys
    sys.path.insert(0, str(sys_path))
    from projects.mmdet3d_plugin.ops.deformable_aggregation import DeformableAggregationFunction

    op = DeformableAggregationCustomOp.register()
    inputs = make_fixed_inputs(device=device)

    with torch.no_grad():
        torch_output = DeformableAggregationFunction.apply(*inputs)
        custom_output = op(*inputs)

    print("PyTorch ext vs registered custom op:")
    print(f"  shape: {tuple(custom_output.shape)}")
    print(f"  max_abs_diff: {(torch_output - custom_output).abs().max().item():.3e}")

    wrapper = DAFWrapper(op).to(device).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            inputs,
            str(args.output),
            export_params=False,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=[
                "mc_ms_feat",
                "spatial_shape",
                "scale_start_index",
                "sampling_location",
                "weights",
            ],
            output_names=["aggregated_feature"],
            custom_opsets={"sparsedrive": 1},
        )

    import onnx

    model = onnx.load(str(args.output))
    onnx.checker.check_model(model)
    print(f"ONNX: {args.output}")
    print(f"size: {args.output.stat().st_size / 1024 / 1024:.2f} MiB")
    print("opset imports:")
    for entry in model.opset_import:
        print(f"  domain={entry.domain!r}, version={entry.version}")
    print("custom nodes:")
    for node in model.graph.node:
        if node.domain == "sparsedrive":
            print(f"  op_type={node.op_type}, inputs={list(node.input)}, outputs={list(node.output)}")
    print("graph outputs:")
    for value in model.graph.output:
        print("  ", value.name, [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim])


if __name__ == "__main__":
    main()