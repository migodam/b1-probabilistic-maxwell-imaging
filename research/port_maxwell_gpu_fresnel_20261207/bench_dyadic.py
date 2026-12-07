"""Benchmark one in-place, batched 3D dyadic apply on a CUDA device."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


KERNEL = r"""
#include <cupy/complex.cuh>
extern "C" __global__
void dyadic(complex<float>* x, const complex<float>* g, int volume, int count, int adjoint) {
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count) return;
    const int j = index % volume;
    const int i = (index / volume) * (3 * volume) + j;
    const auto vx = x[i], vy = x[i + volume], vz = x[i + 2 * volume];
    auto xx = g[j], xy = g[j + volume], xz = g[j + 2 * volume];
    auto yy = g[j + 3 * volume], yz = g[j + 4 * volume], zz = g[j + 5 * volume];
    if (adjoint) {
        xx = conj(xx); xy = conj(xy); xz = conj(xz);
        yy = conj(yy); yz = conj(yz); zz = conj(zz);
    }
    x[i] = xx * vx + xy * vy + xz * vz;
    x[i + volume] = xy * vx + yy * vy + yz * vz;
    x[i + 2 * volume] = xz * vx + yz * vy + zz * vz;
}
"""


def numpy_apply(field, spectrum, adjoint):
    order = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
    n = field.shape[-1]
    tensor = spectrum[order].astype(np.complex128)
    if adjoint:
        tensor = tensor.conj()
    axes = (-3, -2, -1)
    transformed = np.fft.fftn(field.astype(np.complex128), s=spectrum.shape[-3:], axes=axes)
    output = np.einsum("ijxyz,bjxyz->bixyz", tensor, transformed)
    return np.fft.ifftn(output, axes=axes)[..., :n, :n, :n]


def benchmark(args):
    import cupy as cp
    from cupy.cuda import cufft
    from cupyx.scipy.fft import get_fft_plan

    n, batch = args.n, args.batch
    padded = (2 * n,) * 3
    volume = (2 * n)**3
    rng = np.random.default_rng(20261207)

    def random_field(shape):
        return (rng.standard_normal(shape, dtype=np.float32)
                + 1j * rng.standard_normal(shape, dtype=np.float32))

    host_field = random_field((batch, 3, n, n, n))
    if args.spectrum:
        host_spectrum = np.load(args.spectrum, allow_pickle=False)
        if host_spectrum.shape != (6, *padded) or np.any(~np.isfinite(host_spectrum)):
            raise ValueError("Expected a finite spectrum of shape (6, 2n, 2n, 2n)")
        host_spectrum = np.asarray(host_spectrum, dtype=np.complex64, order="C")
    else:
        host_spectrum = random_field((6, *padded))
    stream = cp.cuda.get_current_stream()
    pool = cp.get_default_memory_pool()
    stream.synchronize()
    free0, total = cp.cuda.runtime.memGetInfo()
    started = perf_counter()
    x = cp.asarray(host_field)
    g = cp.asarray(host_spectrum)
    pad = cp.empty((batch, 3, *padded), dtype=cp.complex64)
    out = cp.empty_like(x)
    nbytes_before_plan = pool.used_bytes()
    plan = get_fft_plan(pad, axes=(-3, -2, -1), value_type="C2C")
    plan_used_bytes = pool.used_bytes() - nbytes_before_plan
    multiply = cp.RawKernel(KERNEL, "dyadic")
    interior = pad[..., :n, :n, :n]
    normalization = np.float32(1 / volume)
    count = batch * volume
    kernel_args = (pad, g, np.int32(volume), np.int32(count), np.int32(args.adjoint))

    def apply():
        pad.fill(0)
        interior[...] = x
        plan.fft(pad, pad, cufft.CUFFT_FORWARD)
        multiply(((count + 255) // 256,), (256,), kernel_args)
        plan.fft(pad, pad, cufft.CUFFT_INVERSE)
        cp.multiply(interior, normalization, out=out)

    apply()
    stream.synchronize()
    cold_ms = 1e3 * (perf_counter() - started)
    reference = numpy_apply(host_field, host_spectrum, args.adjoint)
    err = float(np.linalg.norm(out.get() - reference) / np.linalg.norm(reference))
    if not np.isfinite(err) or err > 3e-6:
        raise RuntimeError(f"GPU result disagrees with the FP64 dyadic reference: {err}")

    for _ in range(args.warmup):
        apply()
    stream.synchronize()
    events = cp.cuda.Event(), cp.cuda.Event()
    device_ms, wall_ms = [], []
    for _ in range(args.repeat):
        dispatch = perf_counter()
        events[0].record(stream)
        apply()
        events[1].record(stream)
        events[1].synchronize()
        wall_ms.append(1e3 * (perf_counter() - dispatch))
        device_ms.append(cp.cuda.get_elapsed_time(*events))
    free, _ = cp.cuda.runtime.memGetInfo()
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    return {
        "device": props["name"].decode(), "cupy": cp.__version__,
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
        "scope": "supplied spectrum" if args.spectrum else "synthetic timing spectrum",
        "n": n, "batch": batch, "adjoint": args.adjoint, "dtype": "complex64",
        "warmup": args.warmup, "repeat": args.repeat, "cold_setup_and_first_apply_ms": cold_ms,
        "device_ms_p50_p95": np.percentile(device_ms, (50, 95)).tolist(),
        "sync_wall_ms_p50_p95": np.percentile(wall_ms, (50, 95)).tolist(),
        "device_ms": device_ms, "sync_wall_ms": wall_ms, "check_rel_l2": err,
        "total_device_bytes": total, "initial_free_bytes": free0,
        "final_free_bytes": free, "plan_pool_delta_bytes": plan_used_bytes,
        "cupy_allocated_bytes": pool.used_bytes(), "cupy_reserved_bytes": pool.total_bytes(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(24, 32), required=True)
    parser.add_argument("--batch", type=int, choices=(1, 4), required=True)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--spectrum", type=Path)
    parser.add_argument("--adjoint", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("Require positive repeat and nonnegative warmup counts")
    report = json.dumps(benchmark(args), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
