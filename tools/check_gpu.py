"""
GPU availability check for NEAT training.

Checks:
  1. NVIDIA driver / nvidia-smi
  2. CUDA toolkit
  3. JAX device detection
  4. JAX GPU compute (runs a small benchmark)

Usage
-----
    python check_gpu.py
"""

from __future__ import annotations

import subprocess
import sys


def _section(title: str) -> None:
    print(f"\n{'=' * 55}")
    print(f"  {title}")
    print("=" * 55)


# ---------------------------------------------------------------------------
# 1. nvidia-smi
# ---------------------------------------------------------------------------
_section("1. NVIDIA Driver  (nvidia-smi)")
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
         "--format=csv,noheader"],
        stderr=subprocess.STDOUT,
        text=True,
    )
    for i, line in enumerate(out.strip().splitlines()):
        name, mem, driver, cap = [x.strip() for x in line.split(",")]
        print(f"  GPU {i}: {name}")
        print(f"         Memory  : {mem}")
        print(f"         Driver  : {driver}")
        print(f"         Compute : {cap}")
    _NVIDIA_FOUND = True
except FileNotFoundError:
    print("  nvidia-smi not found — no NVIDIA driver installed.")
    _NVIDIA_FOUND = False
except subprocess.CalledProcessError as e:
    print(f"  nvidia-smi error: {e.output.strip()}")
    _NVIDIA_FOUND = False


# ---------------------------------------------------------------------------
# 2. CUDA toolkit
# ---------------------------------------------------------------------------
_section("2. CUDA Toolkit  (nvcc)")
try:
    out = subprocess.check_output(
        ["nvcc", "--version"], stderr=subprocess.STDOUT, text=True
    )
    for line in out.strip().splitlines():
        if "release" in line.lower() or "version" in line.lower():
            print(f"  {line.strip()}")
    _CUDA_FOUND = True
except FileNotFoundError:
    print("  nvcc not found — CUDA toolkit not installed (or not on PATH).")
    print("  Note: the NVIDIA driver alone is NOT sufficient for JAX GPU support.")
    _CUDA_FOUND = False
except subprocess.CalledProcessError as e:
    print(f"  nvcc error: {e.output.strip()}")
    _CUDA_FOUND = False


# ---------------------------------------------------------------------------
# 3. JAX device detection
# ---------------------------------------------------------------------------
_section("3. JAX  (device detection)")
try:
    import jax
    import jax.numpy as jnp

    devices = jax.devices()
    backends = set(d.platform for d in devices)

    print(f"  JAX version : {jax.__version__}")
    print(f"  Devices     : {len(devices)}")
    for d in devices:
        print(f"    [{d.platform.upper()}] {d}")

    _JAX_GPU = any(d.platform == "gpu" for d in devices)
    if _JAX_GPU:
        print("\n  ✓  JAX is using the GPU.")
    else:
        print("\n  ✗  JAX is running on CPU only.")
        if _NVIDIA_FOUND and not _CUDA_FOUND:
            print("     → NVIDIA GPU found but CUDA toolkit missing.")
            print("       Install jaxlib with CUDA support:")
            print("       pip install --upgrade 'jax[cuda12]' -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html")
        elif not _NVIDIA_FOUND:
            print("     → No NVIDIA GPU detected on this machine.")

except ImportError:
    print("  JAX is not installed.  Run: pip install jax jaxlib")
    _JAX_GPU = False


# ---------------------------------------------------------------------------
# 4. JAX GPU compute benchmark
# ---------------------------------------------------------------------------
_section("4. JAX Compute Benchmark  (matrix multiply)")
try:
    import jax
    import jax.numpy as jnp
    import time

    N = 4096
    key = jax.random.PRNGKey(0)
    A = jax.random.normal(key, (N, N))
    B = jax.random.normal(key, (N, N))

    # Warm-up
    _ = jnp.dot(A, B).block_until_ready()

    t0 = time.perf_counter()
    for _ in range(5):
        C = jnp.dot(A, B).block_until_ready()
    elapsed = (time.perf_counter() - t0) / 5

    device = jax.devices()[0].platform.upper()
    print(f"  {N}×{N} matmul on {device}: {elapsed * 1000:.1f} ms/call")

    if elapsed < 0.05:
        print("  → GPU acceleration confirmed (< 50 ms for 4096² matmul).")
    elif elapsed < 0.5:
        print("  → CPU performance — typical for CPU-only JAX.")
    else:
        print("  → Slow — possible CPU fallback or cold cache.")

except Exception as e:
    print(f"  Benchmark failed: {e}")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
_section("Summary")
try:
    import jax
    devices = jax.devices()
    gpu_devices = [d for d in devices if d.platform == "gpu"]

    if gpu_devices:
        print("  ✓  NVIDIA GPU is available and JAX is using it.")
        print("     NEAT forward passes will run on GPU automatically.")
        print("     To maximise GPU use, consider --workers 1 (avoid")
        print("     spawning 12 NumPy workers that compete with JAX).")
    else:
        print("  ✗  No GPU available to JAX.")
        print("     Training will use CPU multiprocessing (--workers N).")
        if _NVIDIA_FOUND:
            print("\n  To enable GPU support, install the CUDA-compatible JAX:")
            print("  pip install --upgrade 'jax[cuda12]' \\")
            print("    -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html")
except ImportError:
    print("  JAX not installed — GPU status unknown.")
