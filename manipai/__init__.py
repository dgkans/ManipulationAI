"""Simulated pick and place from camera demonstrations. Select GPU offscreen rendering under WSL."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
if os.path.exists("/dev/dxg") and "GALLIUM_DRIVER" not in os.environ:
    os.environ["GALLIUM_DRIVER"] = "d3d12"  # Mesa's D3D12 backend; the default falls back to slow llvmpipe
    os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
