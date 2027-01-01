"""Environment verification: checks every layer of the SparseDrive-TRT stack."""
import sys

print("=" * 60)
print("SparseDrive-TRT environment check")
print("=" * 60)

# Layer 1: torch + GPU
import torch
assert torch.cuda.is_available(), "CUDA not available"
print(f"[1/5] torch {torch.__version__} | {torch.cuda.get_device_name(0)} "
      f"| sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}")
x = torch.randn(64, 64, device="cuda")
assert (x @ x).isfinite().all()

# Layer 2: mmcv CUDA ops
import mmcv
from mmcv.ops import nms
boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=torch.float32, device="cuda")
_, keep = nms(boxes, torch.tensor([0.9, 0.8], device="cuda"), 0.5)
print(f"[2/5] mmcv {mmcv.__version__} | NMS CUDA op OK")

# Layer 3: flash-attn
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
flash_attn_func(q, q, q, causal=True)
print("[3/5] flash-attn forward OK")

# Layer 4: mmdet
import mmdet
print(f"[4/5] mmdet {mmdet.__version__}")

# Layer 5: deformable_aggregation custom op
sys.path.insert(0, "/home/oliver/projects/SparseDrive")
import deformable_aggregation_ext as ext
assert hasattr(ext, "deformable_aggregation_forward")
print("[5/5] deformable_aggregation op OK")

print("=" * 60)
print("ALL CHECKS PASSED")
