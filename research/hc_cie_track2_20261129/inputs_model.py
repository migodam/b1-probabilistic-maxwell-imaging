"""Frozen public observations and finite-grid TM Green kernels for track 2.

The command-line preparation step freezes the one same-grid clean control.
Training code uses load(). Ground-truth material and withheld ports have
separate offline scoring entry points.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
from scipy import fft, linalg
from scipy.special import hankel1, jv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKTREES = ROOT / "research/delegated/max_struct_r1"
R8_ROOT = WORKTREES / "r8_worktree"
R13_ROOT = WORKTREES / "r13_worktree/research/research_max_struct_r13"
TOP_RUNS = ROOT / "research/top_venue_killtest_20261120/.runs"
FRESNEL_DIR = ROOT / "research/delegated/a2_literature/data/2005_iop_21_6_S09"
LEGACY_DIR = HERE / "inputs/HC_CIE_research_20261129/source_arrays/legacy_inputs/.runs/public"

LEGACY = "la180_austria_rot0_eps3p5"
CLEAN = LEGACY + "_samegrid_clean"
CLEAN_PATH = HERE / "inputs" / (CLEAN + ".npz")
AUSTRIA = (
    "austria_eps4_400MHz",
    "austria_eps3p5_600MHz",
    "austria_eps7_400MHz",
)
R13 = tuple("r13_fresh_" + suffix for suffix in ("0007", "0016", "0029", "0037", "0044"))
MEASURED = (
    "FoamTwinDielTM_8GHz_13tx",
    "FoamTwinDielTM_8GHz_6tx",
    "FoamDielIntTM_6GHz_6tx",
    "FoamDielIntTM_8GHz_6tx",
    "FoamDielExtTM_6GHz_6tx",
    "FoamDielExtTM_8GHz_6tx",
)
CASE_IDS = (LEGACY, CLEAN) + AUSTRIA + R13 + MEASURED


def _bump(counts, key, number=1):
    counts[key] = counts.get(key, 0) + number


@lru_cache(maxsize=1)
def _native_imports():
    staged = HERE / "inputs/reference"
    for source in (R8_ROOT, staged):
        if (source / "research/research_max_struct_r8/src/paper_physics.py").is_file():
            if str(source) not in sys.path:
                sys.path.insert(0, str(source))
    from research.research_max_struct_r8.src.paper_physics import austria
    from research.research_z_alg_r4_diversity.src.physics import Regularizer
    return Regularizer, austria


class FFTGreen:
    """Crop a circular convolution to apply the finite-grid Toeplitz matrix."""

    def __init__(self, kernel, shape, counts):
        self.shape = shape
        self.n = int(np.prod(shape))
        self.pad = kernel.shape
        self.cost = Counter() if counts is None else counts
        self.diagonal = kernel[0, 0]
        self.spectrum = fft.fftn(kernel)
        self._adjoint_spectrum = self.spectrum.conj()
        _bump(self.cost, "Green_kernel_FFT_setup")
        _bump(self.cost, "Green_kernel_FFT_2D_transforms")

    def apply(self, current, adjoint=False):
        x = np.asarray(current, dtype=np.complex128)
        if x.ndim not in (1, 2) or x.shape[0] != self.n:
            raise ValueError("Expected cell vector or cell-by-source matrix")
        nrhs = 1 if x.ndim == 1 else x.shape[1]
        work = x.reshape(self.n, nrhs).T.reshape((nrhs,) + self.shape)
        f = fft.fftn(work, s=self.pad, axes=(-2, -1))
        f *= self._adjoint_spectrum if adjoint else self.spectrum
        out = fft.ifftn(f, axes=(-2, -1), overwrite_x=True)
        _bump(self.cost, "Green_adjoint_calls" if adjoint else "Green_forward_calls")
        _bump(self.cost, "Green_FFT_calls")
        _bump(self.cost, "Green_IFFT_calls")
        _bump(self.cost, "Green_FFT_2D_transforms", nrhs)
        _bump(self.cost, "Green_IFFT_2D_transforms", nrhs)
        result = out[:, :self.shape[0], :self.shape[1]]
        return result.reshape(nrhs, self.n).T.reshape(x.shape)

    def adjoint(self, current):
        return self.apply(current, adjoint=True)


def _green_kernel(centers, shape, radius, k, archived_dense=None):
    grid = centers.reshape(shape + (2,))
    i, j = np.meshgrid(*(np.arange(1 - size, size) for size in shape), indexing="ij")
    pad = tuple(fft.next_fast_len(2 * size - 1) for size in shape)
    kernel = np.zeros(pad, dtype=np.complex128)
    if archived_dense is None:
        v0 = grid[1, 0] - grid[0, 0]
        v1 = grid[0, 1] - grid[0, 0]
        d = np.linalg.norm(i[..., None] * v0 + j[..., None] * v1, axis=-1)
        zero = (i == 0) & (j == 0)
        value = .5j * np.pi * k * radius * jv(1, k * radius) * hankel1(0, k * np.where(zero, 1., d))
        value[zero] = .5j * np.pi * k * radius * hankel1(1, k * radius) - 1
    else:
        for_index = np.maximum(i, 0) * shape[1] + np.maximum(j, 0)
        from_index = np.maximum(-i, 0) * shape[1] + np.maximum(-j, 0)
        value = archived_dense[for_index, from_index]
    kernel[i % pad[0], j % pad[1]] = value
    return kernel


@dataclass(frozen=True)
class Case:
    id: str
    B: np.ndarray
    S: np.ndarray
    Y: np.ndarray
    mask: np.ndarray | None
    shape: tuple[int, int]
    centers: np.ndarray
    dx: float
    radius: float
    k0: float
    lower: float
    upper: float
    m_init: np.ndarray
    delta: float
    reg: object
    metadata: dict
    _kernel0: np.ndarray

    def green(self, alpha=0.0, counts=None):
        """D2 changes internal k only, using k0 + i alpha in native inverse length."""
        alpha = float(alpha)
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Expected nonnegative attenuation in inverse meters")
        kernel = self._kernel0
        if alpha:
            kernel = _green_kernel(self.centers, self.shape, self.radius, self.k0 + 1j * alpha)
        return FFTGreen(kernel, self.shape, counts)

    @property
    def g0(self):
        return self.green()

    @property
    def measured(self):
        return self.id in MEASURED

    @property
    def n(self):
        return self.B.shape[0]

    @property
    def ns(self):
        return self.B.shape[1]

    @property
    def nr(self):
        return self.S.shape[0]

    @property
    def y2(self):
        return float(np.vdot(self.Y, self.Y).real)


def _path(case_id):
    if case_id in (LEGACY, CLEAN):
        return LEGACY_DIR / (LEGACY + ".npz")
    if case_id in R13:
        return R13_ROOT / "data_public/fresh48" / (case_id + ".npz")
    if case_id in AUSTRIA + MEASURED:
        return TOP_RUNS / "public" / (case_id + ".npz")
    raise KeyError(f"Unknown track 2 case {case_id}")


@lru_cache(maxsize=1)
def _r13_manifest():
    manifest = json.loads((R13_ROOT / "data_public/fresh48/MANIFEST.json").read_text())
    return {entry["case_id"]: entry for entry in manifest["case_files"]}


def _top_data(raw):
    record = json.loads(raw["case_json"].item())
    online = (
        "suite", "object", "frequency", "side", "width", "aperture", "fine", "tx", "rx",
        "train_sources", "held_sources", "train_channels", "held_channels",
        "calibration_median_validation", "calibration_max_validation",
        "noise_relative", "noise_seed", "data_ball_ratio",
    )
    return {key: record[key] for key in online if key in record}


def _scatter_ports(packed, receiver_ids, nr):
    observed = np.zeros((nr, packed.shape[1]), dtype=bool)
    np.put_along_axis(observed, receiver_ids.T, True, axis=0)
    if np.count_nonzero(observed) != packed.size:
        raise ValueError("Archived receiver IDs have a repeated channel within a source")
    values = np.zeros(observed.shape, dtype=packed.dtype)
    np.put_along_axis(values, receiver_ids.T, packed, axis=0)
    return values, observed


def _new_case(case_id, B, S, Y, mask, centers, shape, k0, radius, delta, metadata,
              *, archived_green=None, lower=0., upper=20., m_init=None):
    shape = tuple(int(size) for size in shape)
    dx = float(np.linalg.norm(centers.reshape(shape + (2,))[0, 1] - centers[0]))
    Regularizer, _ = _native_imports()
    reg = Regularizer(shape, smooth=1e-4, tv=1e-4, epsilon=.01)
    initial = np.zeros(len(centers)) if m_init is None else m_init
    kernel = _green_kernel(centers, shape, radius, k0, archived_green)
    for arr in (B, S, Y, mask, centers, initial, kernel):
        if arr is not None:
            arr.setflags(write=False)
    return Case(case_id, B, S, Y, mask, shape, centers, dx, radius, k0, lower, upper,
                initial, delta, reg, metadata, kernel)


def load(case_id):
    """Load the exact public inverse problem, including its native scale."""
    path = _path(case_id)
    with np.load(path, allow_pickle=False) as raw:
        if case_id in R13:
            entry = _r13_manifest()[case_id].copy()
            entry.update(observation_id=case_id, cohort_id="r13_fresh48",
                         archive=str(path), material_id=case_id)
            return _new_case(
                case_id, raw["E0"], raw["S"], raw["Y"], None, raw["coords"], raw["grid_shape"],
                raw["k"].item(), raw["cell_radius"].item(), raw["delta"].item(), entry,
                archived_green=raw["G"], lower=raw["lower"].item(), upper=raw["upper"].item(),
                m_init=raw["m_init"],
            )

        metadata = _top_data(raw)
        Y = raw["Y"]
        S = raw["S"]
        mask = None
        delta = raw["delta"].item()
        metadata.update(observation_id=case_id, archive=str(path))
        if case_id in MEASURED:
            Y, mask = _scatter_ports(Y, raw["rx_ids"], len(S))
            metadata.update(cohort_id="fresnel_killtest", material_id=metadata["object"].removesuffix("TM"),
                            measurement_source=str(FRESNEL_DIR / (metadata["object"] + ".exp")))
        elif case_id in AUSTRIA:
            metadata.update(cohort_id="killtest_2d", material_id={
                AUSTRIA[0]: "Austria/eps4", AUSTRIA[1]: "Austria/eps3p5", AUSTRIA[2]: "Austria/eps7",
            }[case_id])
        else:
            metadata.update(cohort_id="la_legacy12", material_id="Austria/eps3p5")
        if case_id == CLEAN:
            with np.load(CLEAN_PATH, allow_pickle=False) as derived:
                Y = derived["Y"]
                generation = json.loads(derived["generation_json"].item())
            metadata.pop("noise_seed")
            metadata.update(cohort_id="track2_samegrid_control", fine=metadata["side"], noise_relative=0.,
                            generated_input=str(CLEAN_PATH), generation=generation)
            delta = 0.
        return _new_case(
            case_id, raw["E"], S, Y, mask, raw["centers"], (metadata["side"],) * 2,
            raw["k"].item(), raw["radius"].item(), delta, metadata,
        )


def load_truth(case_id):
    """Offline material reference only; never called by load()."""
    if case_id in MEASURED:
        return None
    if case_id in R13:
        with np.load(R13_ROOT / "sealed_truth/fresh48" / (case_id + ".npz"), allow_pickle=False) as data:
            return data["material_coarse"]

    _, austria = _native_imports()
    with np.load(_path(case_id), allow_pickle=False) as data:
        record = json.loads(data["case_json"].item())
        centers = data["centers"]
    if case_id in (LEGACY, CLEAN):
        return austria(centers, record["eps"])
    # Native TOP scorer integrates the material over each cell on an 8x8 rule.
    h = record["width"] / record["side"]
    q = ((np.arange(8) + .5) / 8 - .5) * h
    a, b = np.meshgrid(q, q)
    sample = centers[:, None, :] + np.column_stack((a.ravel(), b.ravel()))
    return austria(sample.reshape(-1, 2), record["eps"]).reshape(len(centers), -1).mean(axis=1)


def load_heldout(case_id):
    """Offline source holdout, with the actual finite receiver channels."""
    if case_id not in MEASURED:
        raise ValueError(f"Case has no archived measured holdout: {case_id}")
    with np.load(_path(case_id), allow_pickle=False) as public:
        metadata = _top_data(public)
        centers, k0, radius = public["centers"], public["k"].item(), public["radius"].item()
    path = TOP_RUNS / "heldout" / (case_id + ".npz")
    metadata.update(observation_id=case_id, archive=str(path), split="heldout")
    with np.load(path, allow_pickle=False) as raw:
        Y = raw["Y"]
        mask = np.isfinite(Y)
        return _new_case(
            case_id, raw["E"], raw["S"], np.where(mask, Y, 0.), mask, centers,
            (metadata["side"],) * 2, k0, radius, np.nan, metadata,
        )


def _file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare_clean():
    """One offline generation; store only data and provenance in the input NPZ."""
    if CLEAN_PATH.exists():
        return CLEAN_PATH
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    case = load(LEGACY)
    material = load_truth(LEGACY)
    active = np.flatnonzero(material)
    grid0, grid1 = np.divmod(active, case.shape[1])
    pad0, pad1 = case._kernel0.shape
    g = case._kernel0[(grid0[:, None] - grid0) % pad0, (grid1[:, None] - grid1) % pad1]
    system = np.eye(len(active), dtype=np.complex128) - material[active, None] * g
    rhs = material[active, None] * case.B[active]
    current = linalg.solve(system, rhs, check_finite=False)
    Y = case.S[:, active] @ current
    generation = {
        "source_archive": str(_path(LEGACY)), "source_archive_sha256": _file_sha256(_path(LEGACY)),
        "generator": "Dense active-cell solve on original 32x32 collocation grid",
        "material_reference": "legacy centered Austria with epsilon_r=3.5, zero degrees",
        "noise_relative": 0., "state_relative_residual": float(np.linalg.norm(system @ current - rhs) / np.linalg.norm(rhs)),
        "lu_factorizations": 1, "complex_rhs": case.ns, "active_cells": len(active),
        "offline_generation_wall_s": time.perf_counter() - start_wall,
        "offline_generation_cpu_s": time.process_time() - start_cpu,
    }
    with NamedTemporaryFile(dir=CLEAN_PATH.parent, suffix=".npz", delete=False) as temp:
        temporary = Path(temp.name)
        try:
            np.savez(temp, Y=Y, generation_json=np.array(json.dumps(generation)))
            temp.flush()
            try:
                os.link(temporary, CLEAN_PATH)
            except FileExistsError:
                pass
        finally:
            temporary.unlink()
    return CLEAN_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare-clean",))
    parser.parse_args()
    print(prepare_clean())
