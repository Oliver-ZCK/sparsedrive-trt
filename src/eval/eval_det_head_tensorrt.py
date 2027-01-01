#!/usr/bin/env python3
"""Evaluate the TensorRT detection path over the nuScenes val split.

Only the detection task is scored. The detection head runs entirely in
TensorRT, with the temporal state carried between frames exactly as the
runtime would do it; the mapping, motion and planning heads are skipped, so
the run stays cheap enough to iterate on.

The result is the metric-level counterpart of the tensor-level comparison:
the detection score tells whether a quantised engine can stand in for the
PyTorch baseline, which the raw tensor diff cannot answer.
"""

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tensorrt as trt


ROOT = Path.home() / "projects/sparsedrive-trt"
SD_ROOT = Path.home() / "projects/SparseDrive"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from report_utils import artifact_record, invoked_command, report_metadata, write_json
PLUGIN = ROOT / "outputs/trt/libdeformable_aggregation_plugin.so"
ONNX = ROOT / "outputs/onnx/det_head_temporal.onnx"
ENGINE = ROOT / "outputs/trt/det_head_temporal_fp32.engine"
DEFAULT_CONFIG = SD_ROOT / "projects/configs/sparsedrive_small_stage2.py"
REPORT = ROOT / "results/eval_trt_det/metrics_summary.json"

MAX_TIME_INTERVAL = 2.0
DEFAULT_TIME_INTERVAL = 0.5

INPUT_NAMES = [
    "img",
    "projection_mat",
    "image_wh",
    "time_interval",
    "mask",
    "has_history",
    "T_global_prev",
    "T_global_inv_cur",
    "cached_feature",
    "cached_anchor",
    "confidence_in",
]
OUTPUT_NAMES = [
    "classification",
    "prediction",
    "quality",
    "instance_feature",
    "anchor_embed",
    "cached_feature_out",
    "cached_anchor_out",
    "confidence_out",
    "temp_confidence",
]


def unwrap(value):
    if hasattr(value, "data"):
        value = value.data
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return value


def build_context(config_path, workers, work_dir):
    """Build the dataset and the ordered loader over the val split."""
    sys.path.insert(0, str(SD_ROOT))
    from mmcv import Config
    from mmdet.datasets import build_dataset, build_dataloader
    import importlib

    importlib.import_module("projects.mmdet3d_plugin")
    cfg = Config.fromfile(str(config_path))
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.work_dir = str(work_dir)
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=workers,
        shuffle=False,
    )
    return cfg, dataset, loader


def load_engine(engine_path):
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
    context = engine.create_execution_context()
    names = [engine.get_binding_name(i) for i in range(engine.num_bindings)]
    shapes = {name: tuple(engine.get_binding_shape(i)) for i, name in enumerate(names)}
    dtypes = {name: trt.nptype(engine.get_binding_dtype(i)) for i, name in enumerate(names)}
    return context, names, shapes, dtypes


def run_frame(context, names, shapes, dtypes, inputs):
    tensors = {}
    for name in names:
        if name not in inputs:
            continue
        torch_dtype = torch.from_numpy(np.empty(0, dtype=dtypes[name])).dtype
        tensor = torch.from_numpy(np.ascontiguousarray(inputs[name])).to(torch_dtype)
        tensor = tensor.reshape(shapes[name]).cuda().contiguous()
        tensors[name] = tensor
    for name in names:
        if name not in tensors:
            tensors[name] = torch.empty(shapes[name], dtype=torch.from_numpy(np.empty(0, dtype=dtypes[name])).dtype, device="cuda")

    stream = torch.cuda.current_stream().cuda_stream
    bindings = [tensors[name].data_ptr() for name in names]
    if not context.execute_async_v2(bindings, stream):
        raise RuntimeError("TensorRT execute failed")
    torch.cuda.current_stream().synchronize()
    return {name: tensors[name].detach().cpu().float().numpy() for name in OUTPUT_NAMES}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    parser.add_argument("--onnx", type=Path, default=ONNX)
    parser.add_argument("--plugin", type=Path, default=PLUGIN)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="frames to run, 0 for all")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "outputs/eval_trt_det")
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    args.config = args.config.expanduser().resolve()
    args.engine = args.engine.expanduser().resolve()
    args.onnx = args.onnx.expanduser().resolve()
    args.plugin = args.plugin.expanduser().resolve()
    args.work_dir = args.work_dir.expanduser().resolve()
    args.report = args.report.expanduser().resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.limit and args.report.resolve() == REPORT.resolve():
        raise ValueError("--limit requires --report to avoid overwriting the full-val result")
    os.chdir(SD_ROOT)

    ctypes.CDLL(str(args.plugin))

    cfg, dataset, loader = build_context(args.config, args.workers, args.work_dir)
    context, names, shapes, dtypes = load_engine(args.engine)

    print("artifacts:")
    for name, artifact_path in (
        ("onnx", args.onnx),
        ("engine", args.engine),
        ("plugin", args.plugin),
    ):
        record = artifact_record(artifact_path)
        print(f"  {name}: {record['file']}")
        print(f"    sha256={record['sha256']}")
        print(f"    size_bytes={record['size_bytes']}")

    from projects.mmdet3d_plugin.models.detection3d.decoder import SparseBox3DDecoder

    decoder = SparseBox3DDecoder()

    num_temp = 600
    embed_dims = 256
    anchor_dim = 11

    state = {
        "cached_feature": np.zeros((1, num_temp, embed_dims), dtype=np.float32),
        "cached_anchor": np.zeros((1, num_temp, anchor_dim), dtype=np.float32),
        "confidence": np.zeros((1, num_temp), dtype=np.float32),
    }
    prev_timestamp = None
    prev_T_global = None

    results = []
    started = time.time()
    for index, data in enumerate(loader):
        if args.limit and index >= args.limit:
            break

        img = unwrap(data["img"])
        projection_mat = unwrap(data["projection_mat"])
        image_wh = unwrap(data["image_wh"])
        timestamp = unwrap(data["timestamp"])
        img_metas = unwrap(data["img_metas"])
        if isinstance(img_metas, list) and len(img_metas) == 1 and isinstance(img_metas[0], list):
            img_metas = img_metas[0]

        timestamp = float(np.asarray(timestamp).reshape(-1)[0])
        T_global = np.stack([np.asarray(m["T_global"], dtype=np.float64) for m in img_metas])
        T_global_inv = np.stack(
            [np.asarray(m["T_global_inv"], dtype=np.float64) for m in img_metas]
        )

        if prev_timestamp is None:
            dt = DEFAULT_TIME_INTERVAL
            mask = 0.0
            has_history = 0.0
        else:
            dt = timestamp - prev_timestamp
            mask = 1.0 if abs(dt) <= MAX_TIME_INTERVAL else 0.0
            has_history = 1.0

        T_global_prev = T_global if prev_T_global is None else prev_T_global

        inputs = {
            "img": img.numpy().astype(np.float32),
            "projection_mat": projection_mat.numpy().astype(np.float32),
            "image_wh": image_wh.numpy().astype(np.float32),
            "time_interval": np.array([dt], dtype=np.float32),
            "mask": np.array([mask], dtype=np.float32),
            "has_history": np.array([has_history], dtype=np.float32),
            "T_global_prev": T_global_prev.astype(np.float32),
            "T_global_inv_cur": T_global_inv.astype(np.float32),
            "cached_feature": state["cached_feature"],
            "cached_anchor": state["cached_anchor"],
            "confidence_in": state["confidence"],
        }
        out = run_frame(context, names, shapes, dtypes, inputs)

        decoded = decoder.decode(
            [torch.from_numpy(out["classification"])],
            [torch.from_numpy(out["prediction"])],
            None,
            [torch.from_numpy(out["quality"])],
            output_idx=-1,
        )[0]
        results.append({"img_bbox": decoded})

        state = {
            "cached_feature": out["cached_feature_out"],
            "cached_anchor": out["cached_anchor_out"],
            "confidence": out["confidence_out"],
        }
        prev_timestamp = timestamp
        prev_T_global = T_global

        if (index + 1) % 500 == 0:
            elapsed = time.time() - started
            print(f"{index + 1} frames, {elapsed:.1f}s", flush=True)

    print(f"inference done: {len(results)} frames in {time.time() - started:.1f}s")

    if args.limit:
        smoke_report = report_metadata(
            "Detection smoke inference",
            invoked_command(),
            "smoke inference only; nuScenes metric evaluation requires the full val split",
            device="cuda:0",
        )
        smoke_report.update({"frames": len(results), "metrics_skipped": True})
        write_json(args.report, smoke_report)
        print(f"Saved smoke report without metrics: {args.report}")
        return

    eval_mode = dict(cfg.evaluation.eval_mode)
    eval_mode.update(
        {
            "with_det": True,
            "with_tracking": False,
            "with_map": False,
            "with_motion": False,
            "with_planning": False,
        }
    )
    metrics = dataset.evaluate(results, eval_mode, metric="bbox")
    print("metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    metrics = json.loads(json.dumps(metrics))
    metric_keys = ["NDS", "mAP", "mATE", "mASE", "mAOE", "mAVE", "mAAE"]
    metric_prefix = "img_bbox_NuScenes/"

    def metric_value(key):
        if key in metrics:
            return float(metrics[key])
        prefixed_key = f"{metric_prefix}{key}"
        if prefixed_key in metrics:
            return float(metrics[prefixed_key])
        raise KeyError(f"metric neither {key!r} nor {prefixed_key!r}")

    detection_metrics = {
        key: metric_value(key) if key in ("NDS", "mAP") else round(metric_value(key), 4)
        for key in metric_keys
    }

    baseline_path = ROOT / "results/baseline_pytorch.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["detection"]
    comparison = {
        key: {
            "tensorrt_fp32": detection_metrics[key],
            "pytorch_baseline": baseline[key],
            "delta": detection_metrics[key] - float(baseline[key]),
        }
        for key in metric_keys
    }

    report = report_metadata(
        "TensorRT FP32 detection evaluation on nuScenes val",
        invoked_command(),
        "detection task only; mapping, motion and planning heads skipped",
        device="cuda:0",
    )
    report.update(
        {
            "frames": len(results),
            "artifacts": {
                "onnx": artifact_record(args.onnx),
                "engine": artifact_record(args.engine),
                "plugin": artifact_record(args.plugin),
            },
            "baseline_source": "results/baseline_pytorch.json",
            "detection_metrics": detection_metrics,
            "comparison_with_baseline": comparison,
            "nuscenes_raw": {
                "nd_score": metric_value("NDS"),
                "mean_ap": metric_value("mAP"),
                "tp_errors": {
                    "trans_err": metric_value("mATE"),
                    "scale_err": metric_value("mASE"),
                    "orient_err": metric_value("mAOE"),
                    "vel_err": metric_value("mAVE"),
                    "attr_err": metric_value("mAAE"),
                },
            },
            "notes": [
                "The detection head runs entirely in TensorRT with the temporal state carried between frames.",
                "The upstream cache is reproduced inside the graph: anchor projection, top-300 merge and top-600 cache.",
                "The baseline is the official checkpoint evaluated with the upstream PyTorch path over the same 6019 frames.",
            ],
        }
    )
    write_json(args.report, report)
    print(f"Saved report: {args.report}")


if __name__ == "__main__":
    main()
