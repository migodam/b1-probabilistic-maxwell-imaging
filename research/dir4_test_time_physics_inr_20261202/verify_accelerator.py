"""Qualified accelerator comparison of states and pullbacks before timed panels."""
from time import perf_counter
import json
from pathlib import Path

import numpy as np
import torch

from em import Wave
from fields import Field, ParameterMap, Sampling


def rel(now, ref):
    return float(np.linalg.norm(now-ref)/max(1e-300, np.linalg.norm(ref)))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA accelerator unavailable")
    torch.set_num_threads(1)
    n24 = next(Path("data/online").glob("*shell_TM*__n24.npz"))
    n48 = next(Path("data/online").glob("*shell_TM*__n48.npz"))
    reports = []
    for f, device_path in [(n24, "dense_cuda"), (n48, "nine_cuda")]:
        with np.load(f, allow_pickle=False) as z:
            problem = dict(z)
        positions = problem["centers"]/float(problem["side"])
        x, y = positions.T
        rng = np.random.default_rng(15112026)
        material = .15+2.*np.exp(-24*((x-.08)**2+(y+.13)**2))
        perturbation = rng.normal(size=len(x))
        cotangent = rng.normal(size=problem["y_train"].shape) + 1j*rng.normal(size=problem["y_train"].shape)
        state = {}
        for backend in ("dense", device_path):
            start = perf_counter()
            wave = Wave(problem, backend)
            field = wave.solve(material)
            state[backend] = (field.y, wave.jvp(field, perturbation), wave.vjp(field, cotangent))
            ledger = dict(wall=perf_counter()-start, counts=dict(wave.counts), residual=field.residual)
            if backend == device_path:
                details = ledger
        differences = [rel(a,b) for a,b in zip(state[device_path], state["dense"])]
        receipt = dict(n=int(problem["n"]), device_path=device_path, relative_errors=differences,
                       device=torch.cuda.get_device_name(), **details)
        reports.append(receipt)
        if max(differences) > 5e-8:
            raise RuntimeError(f"Accelerator did not match original VIE: {receipt}")
    for name in ("rff", "siren", "levelset"):
        paths = []
        for device in ("cpu", "cuda"):
            field = Field(name, 6.5).to(device)
            chart = ParameterMap(field, Sampling.build(24, 3, device=device),
                                 cache_encoding=device == "cuda")
            t = chart.initial + .025*torch.sin(torch.arange(chart.initial.numel(), device=device,
                                                            dtype=chart.initial.dtype))
            t.requires_grad_(True)
            estimated = chart.material(t, (.7, 10., None))
            direction = torch.linspace(-1., 1., estimated.numel(), device=device, dtype=t.dtype)
            backward = torch.autograd.grad(estimated, t, direction)[0]
            paths.append((estimated.detach().cpu().numpy(), backward.detach().cpu().numpy()))
        difference = [rel(a,b) for a,b in zip(*paths)]
        if max(difference) > 1e-9:
            raise RuntimeError(f"CPU/CUDA coordinate map mismatch ({name}): {difference}")
        reports.append(dict(coordinate_map=name, relative_errors=difference))
    print(json.dumps(reports, indent=2), flush=True)
    Path("accelerator_verification.json").write_text(json.dumps(reports, indent=2)+"\n")


if __name__ == "__main__":
    main()
