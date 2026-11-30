"""Portable TAP public inputs and explicitly separate offline scoring loaders."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import os
import time

import numpy as np
from scipy import fft, linalg, sparse
from scipy.special import hankel1, jv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORKTREES = ROOT / "research/delegated/max_struct_r1"
R13_ROOT = WORKTREES / "r13_worktree/research/research_max_struct_r13"
R14_ROOT = WORKTREES / "r14_worktree/research/research_max_struct_r14"
SRAP_ROOT = ROOT / "research/srap_cie_array_study_20261121"
TOP_RUNS = ROOT / "research/top_venue_killtest_20261120/.runs"
BALANCED_FRESNEL = HERE.parent / "hc_cie_parallel_20261129/track4_array_wavefront/fresnel"
PREVIOUS = HERE.parent / "hc_cie_vl_benchmark_20261129"
STAGE1_BUNDLE = HERE / "stage1_online"
SUPPLEMENT_BUNDLE = HERE / "supplement_online"
SCHEMA = "tap_stage1_online_v1"

AUSTRIA_IDS = (
    "austria_eps3p5_400MHz_limited180", "austria_eps4_400MHz",
    "austria_eps4_400MHz_sparse8tx", "austria_eps5p5_400MHz",
    "austria_eps7_400MHz", "austria_eps3p5_600MHz",
)
R13_IDS = tuple(f"r13_fresh_{i:04d}" for i in range(48))
R14_IDS = tuple(f"r14_new_{i:04d}" for i in range(24))
R13_R14_PAIR_IDS = tuple(
    f"{key}__paired_{layout}" for key in R13_IDS + R14_IDS for layout in ("full", "half")
)
FRESNEL_2005_IDS = (
    "FoamTwinDielTM_8GHz_13tx", "FoamTwinDielTM_8GHz_6tx", "FoamDielIntTM_6GHz_6tx",
    "FoamDielIntTM_8GHz_6tx", "FoamDielExtTM_6GHz_6tx", "FoamDielExtTM_8GHz_6tx",
)
STAGE1_IDS = AUSTRIA_IDS + R13_IDS + R14_IDS + FRESNEL_2005_IDS
SRAP_FULL = tuple(f"s2d_{i:03d}__pw360_10x20" for i in range(1, 25))
SRAP_HALF = tuple(f"s2d_{i:03d}__pw180_10x20" for i in range(1, 25))
PAIRED_APERTURE_IDS = R13_R14_PAIR_IDS + tuple(
    key for pair in zip(SRAP_FULL, SRAP_HALF, strict=True) for key in pair
)
SRAP_EXTRA = tuple(
    f"s2d_{i:03d}__{a}" for i in (1, 2, 3, 4, 7, 10)
    for a in ("pw120_10x20", "ls_arc_10x20", "ls_line_opposite_10x20", "ls_line_same_10x20")
)
NOISE_IDS = tuple(
    f"{oid}__noise{pct:02d}" for oid in (AUSTRIA_IDS[0], AUSTRIA_IDS[1], AUSTRIA_IDS[4], R13_IDS[44])
    for pct in (5, 10, 20, 30)
)
INHERITED_IDS = STAGE1_IDS + SRAP_FULL + SRAP_HALF + SRAP_EXTRA + NOISE_IDS
HISTORICAL_NOISE_GAPS = tuple(key for key in NOISE_IDS if key.startswith("r13_"))
PREPARED_NOISE_IDS = tuple(key for key in NOISE_IDS if key not in HISTORICAL_NOISE_GAPS) + tuple(
    key.replace("__noise", "__tap_noise") + "_v1" for key in HISTORICAL_NOISE_GAPS
)
FRESNEL_2001_IDS = tuple(
    f"fresnel_2001_{name}_2GHz__{layout}"
    for name in ("dielTM_dec8f", "twodielTM_8f")
    for layout in ("continuous", "interleaved")
)
FRESNEL_2005_BALANCED_IDS = tuple(
    f"fresnel_2005_{name}_{freq}GHz__{layout}"
    for name in ("FoamTwinDielTM", "FoamDielIntTM", "FoamDielExtTM")
    for freq in (6, 8)
    for layout in ("continuous", "interleaved")
)
SUPPLEMENT_IDS = tuple(dict.fromkeys(
    tuple(key for key in INHERITED_IDS if key not in NOISE_IDS)
    + PREPARED_NOISE_IDS + PAIRED_APERTURE_IDS + FRESNEL_2001_IDS + FRESNEL_2005_BALANCED_IDS
))
ONLINE_OPERATOR_KEYS = ("S", "centers", "kernel0", "shape", "k0", "radius")
ONLINE_OBSERVATION_KEYS = ("B", "Y", "mask", "source_ids", "receiver_ids", "m_init")


def _bump(counts, name, n=1):
    counts[name] = counts.get(name, 0) + n


class FFTGreen:
    """Exact finite-grid Toeplitz action. Kernel is embedded before FFT."""

    def __init__(self, kernel, shape, counts):
        self.shape = tuple(shape)
        self.n = int(np.prod(shape))
        self.pad = kernel.shape
        self.cost = Counter() if counts is None else counts
        self.diagonal = kernel[0, 0]
        self.spectrum = fft.fftn(kernel)
        self._adjoint = self.spectrum.conj()
        _bump(self.cost, "Green_kernel_FFT_setup")
        _bump(self.cost, "Green_kernel_FFT_2D_transforms")

    def apply(self, current, adjoint=False):
        x = np.asarray(current, dtype=np.complex128)
        if x.ndim not in (1, 2) or x.shape[0] != self.n:
            raise ValueError("expected a cell vector or cell-by-source array")
        nrhs = 1 if x.ndim == 1 else x.shape[1]
        batch = x.reshape(self.n, nrhs).T.reshape((nrhs,) + self.shape)
        spec = fft.fftn(batch, s=self.pad, axes=(-2, -1))
        spec *= self._adjoint if adjoint else self.spectrum
        result = fft.ifftn(spec, axes=(-2, -1), overwrite_x=True)
        _bump(self.cost, "Green_adjoint_calls" if adjoint else "Green_forward_calls")
        _bump(self.cost, "Green_FFT_calls")
        _bump(self.cost, "Green_IFFT_calls")
        _bump(self.cost, "Green_FFT_2D_transforms", nrhs)
        _bump(self.cost, "Green_IFFT_2D_transforms", nrhs)
        cropped = result[:, :self.shape[0], :self.shape[1]]
        return cropped.reshape(nrhs, self.n).T.reshape(x.shape)

    def adjoint(self, current):
        return self.apply(current, adjoint=True)


def _kernel(centers, shape, radius, k, dense=None):
    """R8 disk-pulse lag formula, or lags sampled directly from a stored G."""
    grid = centers.reshape(shape + (2,))
    i, j = np.meshgrid(*(np.arange(1-size, size) for size in shape), indexing="ij")
    pad = tuple(fft.next_fast_len(2 * size - 1) for size in shape)
    kernel = np.zeros(pad, dtype=np.complex128)
    if dense is None:
        v0, v1 = grid[1, 0] - grid[0, 0], grid[0, 1] - grid[0, 0]
        d = np.linalg.norm(i[..., None] * v0 + j[..., None] * v1, axis=-1)
        zero = (i == 0) & (j == 0)
        values = .5j*np.pi*k*radius*jv(1, k*radius)*hankel1(0, k*np.where(zero, 1., d))
        values[zero] = .5j*np.pi*k*radius*hankel1(1, k*radius)-1
    else:
        positive = np.maximum(i, 0) * shape[1] + np.maximum(j, 0)
        negative = np.maximum(-i, 0) * shape[1] + np.maximum(-j, 0)
        values = dense[positive, negative]
    kernel[i % pad[0], j % pad[1]] = values
    return kernel


class Regularizer:
    """Historical real-contrast edge mean of squared and smoothed TV penalties."""

    def __init__(self, shape):
        grid = np.arange(np.prod(shape)).reshape(shape)
        right = np.column_stack((grid[:, :-1].ravel(), grid[:, 1:].ravel()))
        down = np.column_stack((grid[:-1, :].ravel(), grid[1:, :].ravel()))
        pairs = np.vstack((right, down))
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        pairs = pairs[order]
        self.edges = len(pairs)
        self.D = sparse.coo_matrix(
            (np.tile((-1 / 19.5, 1 / 19.5), self.edges),
             (np.repeat(np.arange(self.edges), 2), pairs.ravel())),
            shape=(self.edges, grid.size),
        ).tocsr()
        self.smooth, self.tv, self.epsilon = 1e-4, 1e-4, .01

    def evaluate(self, m):
        d = self.D @ m
        q = np.sqrt(d * d + self.epsilon**2)
        value = self.smooth*np.mean(d*d) + self.tv*np.mean(q-self.epsilon)
        gradient = self.D.T @ ((2*self.smooth*d + self.tv*d/q)/self.edges)
        weights = (2*self.smooth + self.tv/q)/self.edges
        return float(value), gradient, weights


@dataclass(frozen=True)
class Case:
    id: str
    case_id: str
    cohort: str
    suite: str
    B: np.ndarray
    S: np.ndarray
    Y: np.ndarray
    mask: np.ndarray
    shape: tuple[int, int]
    centers: np.ndarray
    dx: float
    radius: float
    k0: float
    lower: float
    upper: float
    m_init: np.ndarray
    delta: float | None
    source_ids: np.ndarray
    receiver_ids: np.ndarray
    reg: Regularizer
    metadata: dict
    _kernel0: np.ndarray
    measured: bool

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

    @property
    def roi_L(self):
        return self.shape[0] * self.dx

    @property
    def historical_start(self):
        """The prior VL runner initialized all arms at clipped zero."""
        return np.full(self.n, max(0., self.lower))

    def green(self, alpha=0.0, counts=None):
        alpha = float(alpha)
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite nonnegative native inverse length")
        kernel = self._kernel0
        if alpha:
            kernel = _kernel(self.centers, self.shape, self.radius, self.k0 + 1j*alpha)
        return FFTGreen(kernel, self.shape, counts)


def _make_case(obs_key, base_id, suite, cohort, B, S, Y, centers, shape, radius, k0, *,
               mask=None, source_ids=None, receiver_ids=None, dense=None, kernel=None,
               lower=0., upper=20., initial=None, delta=None, metadata=None, measured=False):
    shape = tuple(int(x) for x in shape)
    dx = float(np.linalg.norm(centers[1] - centers[0]))
    mask = np.ones(Y.shape, dtype=bool) if mask is None else mask
    source_ids = np.arange(B.shape[1]) if source_ids is None else np.asarray(source_ids, dtype=np.int64)
    receiver_ids = np.arange(S.shape[0]) if receiver_ids is None else np.asarray(receiver_ids, dtype=np.int64)
    initial = np.zeros(B.shape[0]) if initial is None else initial
    kernel = _kernel(centers, shape, radius, k0, dense) if kernel is None else kernel
    for arr in (B, S, Y, centers, mask, source_ids, receiver_ids, initial, kernel):
        arr.setflags(write=False)
    return Case(obs_key, base_id, cohort, suite, B, S, Y, mask, shape, centers, dx, float(radius),
                float(k0), float(lower), float(upper), initial, delta, source_ids, receiver_ids,
                Regularizer(shape), dict(metadata or {}), kernel, measured)


def _scatter(Y, indices, nr, valid=None):
    valid = np.ones(Y.shape, dtype=bool) if valid is None else np.asarray(valid, bool)
    rx, col = indices.T[valid], np.nonzero(valid)[1]
    mask = np.zeros((nr, Y.shape[1]), dtype=bool)
    mask[rx, col] = True
    if np.any(rx < 0) or np.count_nonzero(mask) != np.count_nonzero(valid):
        raise ValueError("invalid or repeated archived source/receiver channel")
    data = np.zeros(mask.shape, dtype=Y.dtype)
    data[rx, col] = Y[valid]
    return data, mask


@lru_cache
def _cohort_manifest(directory):
    manifest = json.loads((directory / "MANIFEST.json").read_text())
    return {row["case_id"]: row for row in manifest["case_files"]}


def _r13_r14_dir(obs_key):
    return (R13_ROOT, "fresh48") if obs_key in R13_IDS else (R14_ROOT, "independent24")


def _r13_r14(obs_key):
    root, family = _r13_r14_dir(obs_key)
    directory = root / "data_public" / family
    path = directory / f"{obs_key}.npz"
    with np.load(path, allow_pickle=False) as z:
        y = z["Y"]
        rec = _cohort_manifest(directory)[obs_key]
        meta = {
            "aperture": rec["receiver_aperture"], "noise_rms": float(z["noise_relative_rms"]),
            "sigma": float(z["sigma"]), "forward_side": int(z["forward_side"]),
            "cross_grid": bool(z["forward_side"] != z["inverse_side"]),
            "observation_path": str(path.relative_to(ROOT)), "material_id": obs_key,
            "provenance": "original_noisy_archive",
        }
        r13 = obs_key in R13_IDS
        sids = np.arange(0, 12, 2) if y.shape[1] == 6 else np.arange(12)
        return _make_case(
            obs_key, obs_key, "r13_48" if r13 else "r14_24",
            "r13_fresh48" if r13 else "r14_independent24",
            z["E0"], z["S"], y, z["coords"], z["grid_shape"], z["cell_radius"].item(), z["k"].item(),
            source_ids=sids, dense=z["G"], lower=z["lower"].item(), upper=z["upper"].item(),
            initial=z["m_init"], delta=z["delta"].item(), metadata=meta,
        )


def _top(obs_key):
    path = TOP_RUNS / "public" / f"{obs_key}.npz"
    measured = obs_key in FRESNEL_2005_IDS
    with np.load(path, allow_pickle=False) as z:
        raw = json.loads(z["case_json"].item())
        y, s = z["Y"], z["S"]
        mask = None
        if measured:
            y, mask = _scatter(y, z["rx_ids"], len(s))
            source_ids = np.asarray(raw["train_sources"]) - 1
            receiver_ids = np.arange(len(s))
            material_id = raw["object"].removesuffix("TM")
        else:
            source_ids, receiver_ids = raw["tx"], raw["rx"]
            material_id = f'Austria/eps{str(raw["eps"]).replace(".", "p").removesuffix("p0")}'
        meta = {
            "aperture": raw.get("aperture", "measured_source_specific"),
            "frequency_Hz": raw["frequency"], "fine": raw["fine"], "noise_relative": raw["noise_relative"],
            "noise_seed": raw.get("noise_seed"), "material_id": material_id,
            "observation_path": str(path.relative_to(ROOT)), "provenance": "original_noisy_archive",
        }
        if measured:
            meta["noise_ball_relative"] = raw["data_ball_ratio"]
            meta["provenance"] = "original_measured_training_archive"
            meta["calibration_median_validation"] = raw["calibration_median_validation"]
        return _make_case(
            obs_key, obs_key, "fresnel_2005" if measured else "austria_6",
            "fresnel_2005" if measured else "austria",
            z["E"], s, y, z["centers"], (raw["side"],)*2, z["radius"].item(), z["k"].item(),
            source_ids=source_ids, receiver_ids=receiver_ids, mask=mask,
            delta=z["delta"].item(), metadata=meta, measured=measured,
        )


def _srap(obs_key):
    path = SRAP_ROOT / "data/public" / f"{obs_key}.npz"
    oid, array = obs_key.split("__", 1)
    with np.load(path, allow_pickle=False) as z:
        raw = json.loads(z["case_json"].item())
        meta = {k: raw[k] for k in ("array", "fine", "noise_relative", "frequency", "source_model") if k in raw}
        meta.update(material_id=oid, observation_path=str(path.relative_to(ROOT)),
                    provenance="original_noisy_archive")
        return _make_case(
            obs_key, obs_key, "array_sweep" if obs_key in SRAP_EXTRA else "srap24_" + array.split("_")[0],
            "srap_main24", z["E"], z["S"], z["Y"], z["centers"], (raw["side"],)*2,
            z["radius"].item(), z["k"].item(), delta=z["delta"].item(), metadata=meta,
        )


@lru_cache(maxsize=1)
def _balanced_geometry():
    rows = json.loads((BALANCED_FRESNEL / "CASES_AND_MASKS.json").read_text())
    keys = ("case", "frequency_GHz", "side", "width", "raw_file", "source_radius_m", "receiver_radius_m")
    return {row["case"]: {key: row[key] for key in keys} for row in rows}


def _fresnel_balanced(obs_key):
    base, layout = obs_key.split("__", 1)
    path = BALANCED_FRESNEL / "public_local" / f"{obs_key}.npz"
    geom = _balanced_geometry()[base]
    cohort = "fresnel_2001" if obs_key in FRESNEL_2001_IDS else "fresnel_2005_balanced"
    material_id = geom["raw_file"].removesuffix(".exp").removesuffix("TM")
    with np.load(path, allow_pickle=False) as z:
        s = z["S"]
        y, mask = _scatter(z["Y"], z["rx_ids"], len(s), z["valid_mask"])
        meta = {
            "material_id": material_id, "layout": layout, "frequency_Hz": geom["frequency_GHz"] * 1e9,
            "noise_relative": None, "source_radius_m": geom["source_radius_m"],
            "receiver_radius_m": geom["receiver_radius_m"],
            "observation_path": str(path.relative_to(ROOT)),
            "provenance": "original_measured_training_archive",
        }
        return _make_case(
            obs_key, base, cohort, cohort, z["E"], s, y, z["centers"],
            (geom["side"],)*2, z["radius"].item(), z["k"].item(), mask=mask, source_ids=z["source_ids"],
            metadata=meta, measured=True,
        )


def load_case(obs_key, bundle=None):
    """Online loader. It opens only a public archive or a sealed online fixture."""
    if bundle is not None:
        return _load_fixture(obs_key, Path(bundle).resolve())
    if obs_key in R13_IDS + R14_IDS:
        return _r13_r14(obs_key)
    if obs_key in AUSTRIA_IDS + FRESNEL_2005_IDS:
        return _top(obs_key)
    if obs_key in SRAP_FULL + SRAP_HALF + SRAP_EXTRA:
        return _srap(obs_key)
    if obs_key in FRESNEL_2001_IDS + FRESNEL_2005_BALANCED_IDS:
        return _fresnel_balanced(obs_key)
    if obs_key in R13_R14_PAIR_IDS:
        return _load_aperture_pair(obs_key)
    if obs_key in HISTORICAL_NOISE_GAPS:
        raise FileNotFoundError(f"Historical random seed was not sealed: use named TAP rematerialization for {obs_key}")
    if obs_key in PREPARED_NOISE_IDS:
        path = HERE / "derived_observations/noise" / f"{obs_key}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Offline preparation needed: {path}")
        return _load_noise(obs_key, path)
    raise KeyError(f"Unknown TAP observation: {obs_key}")


@lru_cache(maxsize=4)
def _read_bundle(path):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["schema"] != SCHEMA:
        raise ValueError("unsupported or unsealed online fixture")
    return manifest["observations"]


@lru_cache(maxsize=32)
def _read_operator(path):
    with np.load(path, allow_pickle=False) as raw:
        if set(raw.files) != set(ONLINE_OPERATOR_KEYS):
            raise ValueError(f"operator fixture fields do not match allowlist: {path}")
        return {k: raw[k] for k in ONLINE_OPERATOR_KEYS}


def _load_fixture(obs_key, bundle):
    meta = _read_bundle(bundle)[obs_key]
    op = _read_operator(bundle / "operators" / f'{meta["operator_id"]}.npz')
    path = bundle / "observations" / f'{meta.get("stored_as", obs_key)}.npz'
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(ONLINE_OBSERVATION_KEYS):
            raise ValueError(f"observation fixture fields do not match allowlist: {path}")
        return _make_case(
            obs_key, meta["case_id"], meta["suite"], meta["cohort"],
            z["B"], op["S"], z["Y"], op["centers"], op["shape"], op["radius"].item(), op["k0"].item(),
            mask=z["mask"], source_ids=z["source_ids"], receiver_ids=z["receiver_ids"], kernel=op["kernel0"],
            lower=meta["lower"], upper=meta["upper"], initial=z["m_init"], delta=meta["delta"],
            metadata=meta["metadata"], measured=meta["measured"],
        )


def _blake2(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "blake2b").hexdigest()


def _operator_id(fields):
    h = hashlib.blake2b(digest_size=32)
    for key in ONLINE_OPERATOR_KEYS:
        value = np.ascontiguousarray(fields[key])
        h.update(f"{key}/{value.dtype.str}/{value.shape}/".encode())
        h.update(value.tobytes())
    return h.hexdigest()


def _save_npz(path, **fields):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **fields)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_json(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def export_stage1(bundle=STAGE1_BUNDLE):
    """Export strictly allowlisted public arrays for the 84 Stage 1 observations."""
    return _export_bundle(bundle, STAGE1_IDS)


def export_supplement(bundle=SUPPLEMENT_BUNDLE):
    """Export the complete inherited, paired-aperture and measured-layout online union."""
    return _export_bundle(bundle, SUPPLEMENT_IDS, reuse=STAGE1_BUNDLE)


def _bundle_file(path, fields, reuse):
    prior = (reuse / path.parent.name / path.name) if reuse is not None else None
    if prior is not None and prior.is_file():
        try:
            os.link(prior, path)
        except OSError:
            pass
        else:
            return {"blake2b": _blake2(path), "bytes": path.stat().st_size}
    _save_npz(path, **fields)
    return {"blake2b": _blake2(path), "bytes": path.stat().st_size}


def _export_bundle(bundle, ids, reuse=None):
    t0, c0 = time.perf_counter(), time.process_time()
    bundle = Path(bundle)
    if (bundle / "manifest.json").exists():
        raise FileExistsError(f"Fixture is sealed already: {bundle}")
    for subdir in ("observations", "operators"):
        (bundle / subdir).mkdir(parents=True, exist_ok=True)
    cases, operators, stored = {}, {}, {}
    for obs_key in ids:
        c = load_case(obs_key)
        op = dict(S=c.S, centers=c.centers, kernel0=c._kernel0,
                  shape=np.asarray(c.shape), k0=np.asarray(c.k0), radius=np.asarray(c.radius))
        operator_id = _operator_id(op)
        if operator_id not in operators:
            operator_path = bundle / "operators" / f"{operator_id}.npz"
            operators[operator_id] = _bundle_file(operator_path, op, reuse)
        source_key = c.case_id if c.metadata.get("pair_operation") == "exact_original_archive" else obs_key
        assert np.isfinite(c.Y).all() and not np.any(c.Y[~c.mask])
        if source_key not in stored:
            obs_path = bundle / "observations" / f"{source_key}.npz"
            fields = {key: getattr(c, key) for key in ONLINE_OBSERVATION_KEYS}
            stored[source_key] = _bundle_file(obs_path, fields, reuse)
        cases[obs_key] = {
            "case_id": c.case_id, "cohort": c.cohort, "suite": c.suite, "operator_id": operator_id,
            "lower": c.lower, "upper": c.upper, "delta": c.delta, "measured": c.measured,
            "shape": c.shape, "tx": c.ns, "rx": c.nr, "channels": int(c.mask.sum()),
            "metadata": c.metadata, **stored[source_key],
        }
        if source_key != obs_key:
            cases[obs_key]["stored_as"] = source_key
    manifest = {
        "schema": SCHEMA, "ids": ids, "operators": operators, "observations": cases,
        "export_wall_s": time.perf_counter() - t0, "export_cpu_s": time.process_time() - c0,
    }
    _save_json(bundle / "manifest.json", manifest)
    return bundle


def verify_stage1(bundle=STAGE1_BUNDLE, *, compare_archives=False):
    """Verify fixture checksums, array allowlists, shape and optional source replay."""
    info = _verify_bundle(bundle, STAGE1_IDS, compare_archives)
    info.pop("unique_observations")
    return info


def verify_supplement(bundle=SUPPLEMENT_BUNDLE, *, compare_archives=False):
    return _verify_bundle(bundle, SUPPLEMENT_IDS, compare_archives)


def _verify_bundle(bundle, ids, compare_archives):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    rows = manifest["observations"]
    stored_as = {meta.get("stored_as", key) for key, meta in rows.items()}
    assert manifest["schema"] == SCHEMA and tuple(manifest["ids"]) == ids
    assert set(rows) == set(ids) and stored_as <= set(ids)
    assert set(p.stem for p in (bundle / "observations").glob("*.npz")) == stored_as
    assert set(p.stem for p in (bundle / "operators").glob("*.npz")) == set(manifest["operators"])
    for key, meta in manifest["operators"].items():
        path = bundle / "operators" / f"{key}.npz"
        assert meta["blake2b"] == _blake2(path) and key == _operator_id(_read_operator(path))
    for source in stored_as:
        assert rows[source]["blake2b"] == _blake2(bundle / "observations" / f"{source}.npz")
    for key, meta in rows.items():
        source = meta.get("stored_as", key)
        assert meta["blake2b"] == rows[source]["blake2b"]
        assert meta["operator_id"] == rows[source]["operator_id"]
        c = load_case(key, bundle)
        assert c.Y.shape == c.mask.shape == (c.nr, c.ns)
        assert c.mask.dtype == np.bool_ and np.isfinite(c.Y).all() and not np.any(c.Y[~c.mask])
        assert meta["channels"] == int(c.mask.sum())
        if compare_archives:
            original = load_case(key)
            for field in (*ONLINE_OBSERVATION_KEYS, "S", "centers", "_kernel0", "lower", "upper", "delta"):
                assert np.array_equal(getattr(c, field), getattr(original, field)), (key, field)
    return {"observations": len(ids), "unique_observations": len(stored_as),
            "operators": len(manifest["operators"]),
            "bytes": sum(rows[key]["bytes"] for key in stored_as)
                     + sum(row["bytes"] for row in manifest["operators"].values())}


def load_truth(obs_key):
    """Offline only. Return the archived grid material, or None for measurements."""
    base = obs_key.split("__", 1)[0]
    if obs_key in FRESNEL_2005_IDS + FRESNEL_2001_IDS + FRESNEL_2005_BALANCED_IDS:
        return None
    if base in R13_IDS + R14_IDS:
        root, family = _r13_r14_dir(base)
        with np.load(root / "sealed_truth" / family / f"{base}.npz", allow_pickle=False) as raw:
            return raw["material_coarse"]
    if obs_key in SRAP_FULL + SRAP_HALF + SRAP_EXTRA:
        with np.load(SRAP_ROOT / "data/truth" / f"{obs_key}.npz", allow_pickle=False) as raw:
            return raw["m"]
    if base in AUSTRIA_IDS:
        with np.load(TOP_RUNS / "public" / f"{base}.npz", allow_pickle=False) as raw:
            rec = json.loads(raw["case_json"].item())
            centers = raw["centers"]
        h = rec["width"] / rec["side"]
        q = ((np.arange(8) + .5) / 8 - .5) * h
        u, v = np.meshgrid(q, q)
        x, y = (centers[:, None, :] + np.column_stack((u.ravel(), v.ravel()))).transpose(2, 0, 1)
        disks = ((x-.3)**2+(y-.6)**2 <= .2**2) | ((x+.3)**2+(y-.6)**2 <= .2**2)
        radius2 = x*x+(y+.2)**2
        return (disks | ((radius2 >= .3**2) & (radius2 <= .6**2))).mean(axis=1) * (rec["eps"] - 1)
    raise KeyError(f"No offline material reference for {obs_key}")


def load_heldout(obs_key, split="source"):
    """Offline only. Return the requested archived out-of-training port family."""
    case = load_case(obs_key)
    if obs_key in FRESNEL_2005_IDS:
        if split != "source":
            raise ValueError("TOP preserves source holdouts only. Use the separate balanced-layout observation for receiver holdouts.")
        with np.load(TOP_RUNS / "public" / f"{obs_key}.npz", allow_pickle=False) as online:
            source_ids = np.array(json.loads(online["case_json"].item())["held_sources"]) - 1
        with np.load(TOP_RUNS / "heldout" / f"{obs_key}.npz", allow_pickle=False) as raw:
            y = raw["Y"]
            mask = np.isfinite(y)
            b = raw["E"]
    elif obs_key in FRESNEL_2001_IDS + FRESNEL_2005_BALANCED_IDS:
        if split not in ("source", "receiver", "source_all", "receiver_all"):
            raise ValueError(f"Unknown measured split {split}")
        with np.load(BALANCED_FRESNEL / "offline_local" / f"{case.case_id}.npz", allow_pickle=False) as raw:
            mask = raw[split]
            source_ids = np.flatnonzero(mask.any(axis=0))
            y, mask, b = raw["Y"][:, source_ids], mask[:, source_ids], raw["E"][:, source_ids]
    else:
        raise ValueError(f"No measured holdout for {obs_key}")
    meta = dict(case.metadata, split=split)
    return _make_case(
        obs_key, case.case_id, case.suite, case.cohort, b, case.S, np.where(mask, y, 0.),
        case.centers, case.shape, case.radius, case.k0, mask=mask, source_ids=source_ids,
        receiver_ids=case.receiver_ids, kernel=case._kernel0, lower=case.lower, upper=case.upper,
        metadata=meta, measured=True,
    )


def _unit_noise(seed, shape):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return noise / np.linalg.norm(noise)


def prepare_noise():
    """Offline materialization. The solver and portable Stage 1 cannot read clean arrays."""
    directory = HERE / "derived_observations/noise"
    directory.mkdir(parents=True, exist_ok=True)
    for key in PREPARED_NOISE_IDS:
        target = directory / f"{key}.npz"
        if target.exists():
            continue
        base, suffix = key.split("__", 1)
        level = int(suffix.removesuffix("_v1")[-2:]) / 100.
        case = load_case(base)
        if base in AUSTRIA_IDS:
            archived_seed = int(case.metadata["noise_seed"])
            w = _unit_noise(archived_seed, case.Y.shape)
            r = float(case.metadata["noise_relative"])
            a, b, c = 1. / r**2 - 1., 2 * np.vdot(w, case.Y).real, -case.y2
            magnitude = (-b + np.sqrt(b*b - 4*a*c)) / (2*a)
            clean = case.Y - magnitude*w
            seed = 20261129 + archived_seed % 10000
            origin = "deterministic_previous_vl_noise_recipe"
        else:
            root, family = _r13_r14_dir(base)
            with np.load(root / "sealed_truth" / family / f"{base}.npz", allow_pickle=False) as raw:
                clean = raw["Y_clean"]
            seed = 20261130
            origin = "new_stable_seed_replaces_unrecorded_python_hash_seed"
        noise = _unit_noise(seed, clean.shape) * (level * np.linalg.norm(clean))
        metadata = {"noise_override": level, "seed": seed, "provenance": origin}
        _save_npz(target, Y=clean+noise, delta=float(np.linalg.norm(noise)),
                  metadata_json=np.asarray(json.dumps(metadata)))
    return directory


def _load_noise(obs_key, path):
    base = obs_key.split("__", 1)[0]
    case = load_case(base)
    with np.load(path, allow_pickle=False) as raw:
        if set(raw.files) != {"Y", "delta", "metadata_json"}:
            raise ValueError(f"Disallowed derived-noise fields: {path}")
        y, delta, revised = raw["Y"], raw["delta"].item(), json.loads(raw["metadata_json"].item())
    y.setflags(write=False)
    metadata = dict(case.metadata, **revised, derived_observation_path=str(path.relative_to(ROOT)))
    return replace(case, id=obs_key, suite="noise_sweep", Y=y, delta=delta, metadata=metadata)


def _noise_ball(sigma, count):
    from scipy.stats import chi2
    return float(sigma * np.sqrt(chi2.ppf(.99, 2 * count) / 2))


@lru_cache(maxsize=2)
def _full_ring_s(family):
    ids = R13_IDS if family == "r13_fresh48" else R14_IDS
    root, folder = _r13_r14_dir(ids[0])
    directory = root / "data_public" / folder
    original = next(rec for rec in _cohort_manifest(directory).values() if rec["receivers"] == 48)
    with np.load(directory / f'{original["case_id"]}.npz', allow_pickle=False) as raw:
        return raw["S"], raw["receivers"]


def _load_aperture_pair(obs_key):
    base, view = obs_key.split("__paired_", 1)
    c = load_case(base)
    common = {"paired_parent_id": base, "native_receivers": c.nr}
    target_nr = 48 if view == "full" else 24
    if c.nr == target_nr:
        return replace(c, id=obs_key, suite="paired_aperture", metadata=dict(
            c.metadata, **common, pair_operation="exact_original_archive"))
    if view == "half":
        y, s = c.Y[:24], c.S[:24]
        pair_operation = "first_24_exact_rows_from_full_archive"
    else:
        path = HERE / "derived_observations/paired_extensions" / f"{base}.npz"
        with np.load(path, allow_pickle=False) as raw:
            if set(raw.files) != {"extra_Y", "generation_json"}:
                raise ValueError(f"Disallowed derived aperture fields: {path}")
            y = np.concatenate((c.Y, raw["extra_Y"]))
        s, _ = _full_ring_s(c.cohort)
        if not np.array_equal(s[:24], c.S):
            raise ValueError(f"Full operator geometry drifts from original half view: {base}")
        pair_operation = "exact_archived_half_with_new_forward_and_noise_extension"
    aperture = "full_circle" if view == "full" else "half_circle"
    meta = dict(c.metadata, **common, aperture=aperture, pair_operation=pair_operation)
    return _make_case(
        obs_key, base, "paired_aperture", c.cohort, c.B, s, y, c.centers, c.shape, c.radius,
        c.k0, source_ids=c.source_ids, kernel=c._kernel0, lower=c.lower, upper=c.upper,
        initial=c.m_init, delta=_noise_ball(c.metadata["sigma"], y.size), metadata=meta,
    )


def _disk_receive(centers, receivers, k, radius):
    distances = np.linalg.norm(receivers[:, None] - centers[None, :], axis=-1)
    return .5j*np.pi*k*radius*jv(1, k*radius)*hankel1(0, k*distances)


def prepare_pair_extensions():
    """Offline forward generation only, retaining each noisy archived half exactly."""
    out = HERE / "derived_observations/paired_extensions"
    out.mkdir(parents=True, exist_ok=True)
    for base in R13_IDS + R14_IDS:
        c = load_case(base)
        if c.nr != 24:
            continue
        path = out / f"{base}.npz"
        if path.exists():
            continue
        t0, c0 = time.perf_counter(), time.process_time()
        root, family = _r13_r14_dir(base)
        with np.load(root / "data_public" / family / f"{base}.npz", allow_pickle=False) as z:
            source_positions, archived_rx = z["sources"], z["receivers"]
        s_full, full_rx = _full_ring_s(c.cohort)
        if not np.array_equal(full_rx[:24], archived_rx) or not np.array_equal(s_full[:24], c.S):
            raise ValueError(f"Cannot extend a different acquisition: {base}")
        with np.load(root / "sealed_truth" / family / f"{base}.npz", allow_pickle=False) as z:
            material, y_clean = z["material_forward"], z["Y_clean"]
        side = c.metadata["forward_side"]
        dx = .96 / side
        u = (np.arange(side) + .5) * dx - .48
        y, x = np.meshgrid(u, u, indexing="ij")
        centers = np.column_stack((x.ravel(), y.ravel()))
        radius = .45*dx
        kernel = _kernel(centers, (side, side), radius, c.k0)
        i, j = np.divmod(np.arange(side**2), side)
        g = kernel[(i[:, None]-i) % kernel.shape[0], (j[:, None]-j) % kernel.shape[1]]
        b = .25j * hankel1(0, c.k0*np.linalg.norm(centers[:, None] - source_positions, axis=-1))
        a = np.eye(material.size) - material[:, None] * g
        rhs = material[:, None]*b
        current = linalg.solve(a, rhs, check_finite=False)
        pred = _disk_receive(centers, full_rx, c.k0, radius) @ current
        rel_forward = float(np.linalg.norm(pred[:24]-y_clean) / np.linalg.norm(y_clean))
        rel_state = float(np.linalg.norm(a @ current-rhs) / np.linalg.norm(rhs))
        if max(rel_forward, rel_state) > 1e-10:
            raise ValueError(f"Old forward could not be replayed for {base}: {rel_forward:g}, {rel_state:g}")
        seed = 202611300000 + (10000 if base in R14_IDS else 0) + int(base[-4:])
        extra = pred[24:]
        rng = np.random.default_rng(seed)
        noise = c.metadata["sigma"] / np.sqrt(2) * (
            rng.standard_normal(extra.shape) + 1j * rng.standard_normal(extra.shape))
        receipt = {
            "parent": base, "receiver_ids": list(range(24, 48)), "forward_side": side,
            "seed": seed, "inherited_sigma": c.metadata["sigma"],
            "original_clean_half_replay_relative": rel_forward, "state_relative_residual": rel_state,
            "forward_LU": 1, "forward_RHS": c.ns, "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0,
        }
        _save_npz(path, extra_Y=extra+noise, generation_json=np.asarray(json.dumps(receipt)))
    return out


def inventory():
    """Read the actual previous campaign CSV and summarize aperture availability."""
    with (PREVIOUS / "all_results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    historical = {}
    for row in rows:
        historical.setdefault(row["suite"], set()).add(row["obs_key"])
    all_keys = set().union(*historical.values())
    if all_keys != set(INHERITED_IDS):
        raise ValueError(f"Historical inventory does not match source specs: {all_keys ^ set(INHERITED_IDS)}")
    groups = (R13_IDS, R14_IDS)
    count = {
        ids[0].split("_", 1)[0]: Counter(
            (c.metadata["aperture"], c.ns, c.nr, c.metadata["forward_side"], c.metadata["noise_rms"])
            for c in map(load_case, ids)
        )
        for ids in groups
    }
    measures = {}
    for key in FRESNEL_2005_IDS + FRESNEL_2001_IDS + FRESNEL_2005_BALANCED_IDS:
        case = load_case(key)
        sch = ("source",) if key in FRESNEL_2005_IDS else ("source", "receiver")
        measures[key] = {"tx": case.ns, "rx": case.nr, "train": int(case.mask.sum()),
                         "held": {split: int(load_heldout(key, split).mask.sum()) for split in sch}}
    return {
        "table_rows": len(rows), "historical_distinct_observations": len(all_keys),
        "suites": {suite: len(keys) for suite, keys in historical.items()},
        "original_acquisition": {family: [{"aperture": p, "tx": tx, "rx": rx, "forward_side": side,
                                          "relative_noise_rms": noise, "objects": v}
                                         for (p, tx, rx, side, noise), v in sorted(table.items())]
                                 for family, table in count.items()},
        "independent_materials_in_96": {"r13": 48, "r14": 24, "srap": 24},
        "original_receivers": {"full_observations": 72, "half_observations": 48,
                               "already_full_and_half_paired_materials": 24},
        "paired_aperture": {"total_id_count": len(PAIRED_APERTURE_IDS),
                            "offline_extensions_on_disk": len(list(
                                (HERE / "derived_observations/paired_extensions").glob("*.npz")))},
        "unsealed_historical_noise_ids": HISTORICAL_NOISE_GAPS,
        "measured_cases": measures,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("export-stage1", "verify-stage1", "export-supplement",
                                       "verify-supplement", "inventory", "prepare-noise",
                                       "prepare-pair-extensions"))
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--compare-archives", action="store_true")
    args = ap.parse_args()
    if args.action == "export-stage1":
        print(export_stage1(args.bundle or STAGE1_BUNDLE))
    elif args.action == "verify-stage1":
        print(json.dumps(verify_stage1(args.bundle or STAGE1_BUNDLE, compare_archives=args.compare_archives)))
    elif args.action == "export-supplement":
        print(export_supplement(args.bundle or SUPPLEMENT_BUNDLE))
    elif args.action == "verify-supplement":
        print(json.dumps(verify_supplement(args.bundle or SUPPLEMENT_BUNDLE,
                                           compare_archives=args.compare_archives)))
    elif args.action == "inventory":
        print(json.dumps(inventory(), indent=2))
    elif args.action == "prepare-noise":
        print(prepare_noise())
    else:
        print(prepare_pair_extensions())


if __name__ == "__main__":
    main()
