"""Blind input loader for the archived P-CIE comparison. No truth imports."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.special import hankel1, jv


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PCIE_PROJECT_ROOT", HERE.parents[1])).expanduser().resolve()
PART1 = ROOT / ".artifacts/va_cie_tap_20261201/part1_current_space"
PART2 = ROOT / ".artifacts/va_cie_tap_20261201/part2_large_scale_engine"
FRESNEL_RESTORED = PART1 / "dispatch/fresnel_restore_verification/online"
SRAP = ROOT / "research/srap_cie_array_study_20261121/data"
TOP = ROOT / "research/top_venue_killtest_20261120/.runs"
LEGACY = ROOT / "research/delegated/max_struct_r1"
AUSTRIA_IDS = (
    "austria_eps3p5_400MHz_limited180",
    "austria_eps4_400MHz",
    "austria_eps4_400MHz_sparse8tx",
    "austria_eps5p5_400MHz",
    "austria_eps7_400MHz",
    "austria_eps3p5_600MHz",
)
QUEUES = ("austria", "p1", "r13", "r14", "srap", "fresnel")
EXPOSURE = {
    "austria": "one published Austria geometry; previous TOP/TAP and Part 1 evaluation",
    "p1": "20 independently generated Part 1 confirmation scenes; previously scored in Part 1",
    "r13": "48 original R13 Fresh48 materials, previously scored",
    "r14": "24 separately generated R14 Indep24 materials, previously scored",
    "srap": "24 SRAP Main24 materials with two paired apertures, previously scored",
    "fresnel": "5 experimental object configurations, previously scored",
    "development": "exposed Part 1 development scenes",
}


@lru_cache(maxsize=12)
def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _legacy_directory(queue):
    run, subset = ("13", "fresh48") if queue == "r13" else ("14", "independent24")
    study = LEGACY / f"r{run}_worktree/research/research_max_struct_r{run}"
    return study, subset


def _bundle_record(root, case_id, queue, object_id, fresnel_group=None):
    row = _read_json(root / "manifest.json")["observations"][case_id]
    return dict(case_id=case_id, object_id=object_id, queue=queue,
                observation=root / "observations" / f"{case_id}.npz",
                operator=root / "operators" / f"{row['operator_id']}.npz",
                measured=row["measured"], shape=row["shape"], tx=row["tx"],
                rx=row["rx"], channels=row["channels"], bounds=[row["lower"], row["upper"]],
                delta=row["delta"], group=fresnel_group, metadata=row["metadata"])


def _archive_records():
    root = PART1 / "inputs/archive"
    for key in AUSTRIA_IDS:
        yield _bundle_record(root, key, "austria", "Austria")
    root = PART1 / "inputs/primary"
    for key in _read_json(root / "manifest.json")["ids"]:
        yield _bundle_record(root, key, "p1", key.split("__")[0])


def _historical_records():
    for native in _legacy_records():
        row = _bundle_record(PART1 / "inputs/archive", native["case_id"], native["queue"], native["object_id"])
        row["metadata"] = {**native["metadata"], **row["metadata"]}
        row["metadata"]["native_observation_path"] = str(native["observation"].relative_to(ROOT))
        yield row
    for row in _srap_records():
        yield row


def _legacy_records():
    for queue in ("r13", "r14"):
        study, subset = _legacy_directory(queue)
        directory = study / "data_public" / subset
        manifest = _read_json(directory / "MANIFEST.json")
        for row in manifest["case_files"]:
            case_id = row["case_id"]
            yield dict(case_id=case_id, object_id=case_id, queue=queue,
                       observation=study / row["input_file"], operator=None, measured=False,
                       shape=[row["inverse_side"]] * 2, tx=row["sources"], rx=row["receivers"],
                       channels=row["sources"] * row["receivers"],
                       bounds=[manifest["lower"], manifest["upper"]],
                       delta=row["delta_noise_only"], group=None,
                       metadata=dict(aperture=row["receiver_aperture"],
                                     forward_side=row["forward_side"],
                                     noise_relative_rms=row["relative_noise_RMS"],
                                     sigma=row["sigma"],
                                     model_mismatch_status=row["model_mismatch_status"],
                                     provenance="original_noisy_archive"))


def _srap_records():
    for row in _read_json(SRAP / "cases.json"):
        if row["cohort"] != "confirmation":
            continue
        if row["array"] not in ("PW360_10x20", "PW180_10x20"):
            continue
        key = row["case"]
        yield dict(case_id=key, object_id=row["object_id"], queue="srap",
                   observation=SRAP / "public" / f"{key}.npz", operator=None, measured=False,
                   shape=[row["side"]] * 2, tx=row["tx_count"], rx=row["rx_count"],
                   channels=row["train_channels"], bounds=[0., 20.], delta=None, group=None,
                   metadata=dict(aperture=row["array"], fine_side=row["fine"],
                                 width=row["width"], noise_relative=row["noise_relative"],
                                 source_wave=row["tx_kind"], frequency_Hz=row["frequency"],
                                 provenance="original_noisy_archive"))


def _fresnel_records():
    root = PART1 / "inputs/archive"
    manifest = _read_json(root / "manifest.json")
    for case_id in manifest["ids"]:
        if not manifest["observations"][case_id]["measured"]:
            continue
        if case_id.startswith("fresnel_2001_"):
            group, object_id = "2001_balanced", case_id.split("_2GHz")[0]
        elif case_id.startswith("fresnel_2005_"):
            group, object_id = "2005_balanced", case_id.split("_")[2]
        else:
            group, object_id = "2005_original", case_id.split("_")[0]
        yield _bundle_record(root, case_id, "fresnel", object_id, group)


@lru_cache(maxsize=1)
def _records():
    records = {}
    for row in (*_archive_records(), *_historical_records(), *_fresnel_records()):
        key = row["case_id"]
        if key in records:
            raise ValueError(f"Duplicate P-CIE observation ID {key}")
        metadata = dict(row["metadata"], object_id=row["object_id"], exposure=EXPOSURE[row["queue"]])
        # Archived seeds and identifiers are provenance only. No model or tuning
        # inputs should depend on them. Limit the online envelope to known fields.
        row["metadata"] = {key: value for key, value in metadata.items() if key not in
                           {"noise_seed", "generator_seed", "material_id"}}
        records[row["case_id"]] = row
    return records


def list_cases(queue=None):
    """Return public manifest rows for an observation queue or measured slice."""
    if queue == "development":
        return _serialize_records(_development_records().values(), {queue})
    if queue == "historical":
        accepted = {"r13", "r14", "srap"}
    elif queue is None:
        accepted = set(QUEUES)
    elif queue in QUEUES or queue in {"2001_balanced", "2005_original", "2005_balanced"}:
        accepted = {queue}
    else:
        raise KeyError(f"Unknown P-CIE queue {queue}")
    return _serialize_records(_records().values(), accepted)


def _serialize_records(records, accepted):
    rows = []
    for row in records:
        if row["queue"] not in accepted and row["group"] not in accepted:
            continue
        rows.append({key: (str(value.relative_to(ROOT)) if isinstance(value, Path)
                           else value.copy() if isinstance(value, (dict, list)) else value)
                     for key, value in row.items()})
    return rows


@lru_cache(maxsize=1)
def _development_records():
    root = PART1 / "inputs/development"
    return {case_id: _bundle_record(root, case_id, "development", case_id.split("__")[0])
            for case_id in _read_json(root / "manifest.json")["ids"]}


class FFTGreen:
    """Finite non-periodic Toeplitz operator on C-order vectors or matrices."""

    def __init__(self, kernel, side, dense=None):
        self.kernel = kernel
        self.side = side
        self.shape = (side * side,) * 2
        self.pad = kernel.shape
        self.diagonal = kernel[0, 0]
        self.spectrum = fft.fftn(kernel)
        self.dense = dense

    def apply(self, current, adjoint=False):
        x = np.asarray(current)
        if x.ndim not in (1, 2) or x.shape[0] != self.shape[0]:
            raise ValueError("Expected a cell vector or cell-by-source matrix")
        side = self.side
        batch = x.reshape(side, side, -1)
        transformed = fft.fftn(batch, s=self.pad, axes=(0, 1))
        spectrum = self.spectrum.conj() if adjoint else self.spectrum
        transformed *= spectrum[:, :, None]
        output = fft.ifftn(transformed, axes=(0, 1), overwrite_x=True)
        return output[:side, :side].reshape(x.shape)

    def __call__(self, current):
        return self.apply(current)

    def __matmul__(self, current):
        return self.apply(current)

    def adjoint(self, current):
        return self.apply(current, adjoint=True)

    def dense_matrix(self):
        if self.dense is not None:
            return self.dense
        index = np.arange(self.shape[0])
        row, col = np.divmod(index, self.side)
        return self.kernel[(row[:, None] - row) % self.pad[0],
                           (col[:, None] - col) % self.pad[1]]


def _disk_kernel(centers, side, radius, k, dense=None):
    """Sample stored dense lags or apply the archived R8 disk-pulse formula."""
    lag = np.arange(1 - side, side)
    i, j = np.meshgrid(lag, lag, indexing="ij")
    pad = fft.next_fast_len(2 * side - 1)
    kernel = np.zeros((pad, pad), dtype=np.complex128)
    if dense is None:
        row_step = centers[side] - centers[0]
        col_step = centers[1] - centers[0]
        dist = np.linalg.norm(i[..., None] * row_step + j[..., None] * col_step, axis=-1)
        zero = (i == 0) & (j == 0)
        values = .5j * np.pi * k * radius * jv(1, k * radius) * hankel1(0, k * np.where(zero, 1., dist))
        values[zero] = .5j * np.pi * k * radius * hankel1(1, k * radius) - 1.
    else:
        positive = np.maximum(i, 0) * side + np.maximum(j, 0)
        negative = np.maximum(-i, 0) * side + np.maximum(-j, 0)
        values = dense[positive, negative]
    kernel[i % pad, j % pad] = values
    return kernel


@dataclass(frozen=True)
class BlindCase:
    case_id: str
    object_id: str
    queue: str
    S: np.ndarray
    B: np.ndarray
    Y: np.ndarray
    M: np.ndarray
    G: FFTGreen
    side: int
    k: float
    dx: float
    radius: float
    centers: np.ndarray
    bounds: tuple[float, float]
    initial: np.ndarray
    delta: float | None
    source_ids: np.ndarray
    receiver_ids: np.ndarray
    measured: bool
    metadata: dict

    @property
    def id(self):
        return self.case_id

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
    def shape(self):
        return (self.side, self.side)

    @property
    def roi_L(self):
        return self.side * self.dx

    @property
    def kL(self):
        return self.k * self.roi_L

    @property
    def mask(self):
        return self.M

    @property
    def k0(self):
        return self.k

    @property
    def lower(self):
        return self.bounds[0]

    @property
    def upper(self):
        return self.bounds[1]

    @property
    def m_init(self):
        return self.initial


def _load_bundle(row):
    with np.load(row["observation"], allow_pickle=False) as obs:
        if set(obs.files) != {"B", "Y", "mask", "source_ids", "receiver_ids", "m_init"}:
            raise ValueError(f"Unexpected fields in online archive {row['observation']}")
        B, Y, M, source, receiver, initial = (obs[key] for key in
                                             ("B", "Y", "mask", "source_ids", "receiver_ids", "m_init"))
    with np.load(row["operator"], allow_pickle=False) as op:
        if set(op.files) != {"S", "centers", "kernel0", "shape", "k0", "radius"}:
            raise ValueError(f"Unexpected fields in online operator {row['operator']}")
        S, centers, kernel = (op[key] for key in ("S", "centers", "kernel0"))
        k, radius = op["k0"].item(), op["radius"].item()
        if tuple(op["shape"]) != tuple(row["shape"]):
            raise ValueError(f"Operator/manifest grid mismatch for {row['case_id']}")
    return (S, B, Y, M, centers, kernel, k, radius, initial, row["delta"], source, receiver, None)


def _load_legacy(row):
    with np.load(row["observation"], allow_pickle=False) as obs:
        S, B, Y, centers, dense = (obs[key] for key in ("S", "E0", "Y", "coords", "G"))
        k, radius, delta = (obs[key].item() for key in ("k", "cell_radius", "delta"))
        initial = obs["m_init"]
        if tuple(obs["grid_shape"]) != tuple(row["shape"]):
            raise ValueError(f"Legacy operator/manifest grid mismatch for {row['case_id']}")
        if (obs["lower"].item(), obs["upper"].item()) != tuple(row["bounds"]):
            raise ValueError(f"Legacy operator/manifest box mismatch for {row['case_id']}")
    source = np.arange(0, 12, 2) if B.shape[1] == 6 else np.arange(12)
    receiver = np.arange(S.shape[0])
    M = np.ones(Y.shape, dtype=bool)
    kernel = _disk_kernel(centers, row["shape"][0], radius, k, dense=dense)
    return (S, B, Y, M, centers, kernel, k, radius, initial, delta, source, receiver, dense)


def _load_srap(row):
    with np.load(row["observation"], allow_pickle=False) as obs:
        declared = json.loads(obs["case_json"].item())
        if (declared["case"] != row["case_id"] or declared["object_id"] != row["object_id"]
                or declared["side"] != row["shape"][0]):
            raise ValueError(f"SRAP observation identity mismatch in {row['observation']}")
        B, S, Y, centers = (obs[key] for key in ("E", "S", "Y", "centers"))
        k, radius, delta = (obs[key].item() for key in ("k", "radius", "delta"))
    source, receiver = np.arange(B.shape[1]), np.arange(S.shape[0])
    M = np.ones(Y.shape, dtype=bool)
    kernel = _disk_kernel(centers, row["shape"][0], radius, k)
    return (S, B, Y, M, centers, kernel, k, radius, np.zeros(len(B)), delta, source, receiver, None)


@lru_cache(maxsize=1)
def _native_legacy():
    return {row["case_id"]: row for row in _legacy_records()}


def load_case(case_id, *, native_legacy=False):
    """Read training fields. Native matched-grid legacy input is diagnostic."""
    row = _development_records()[case_id] if case_id.startswith("va1_dev_") else _records()[case_id]
    if native_legacy and row["queue"] in {"r13", "r14"}:
        row = _native_legacy()[case_id]
    loader = _load_bundle if row["operator"] is not None else (
        _load_srap if row["queue"] == "srap" else _load_legacy)
    S, B, Y, M, centers, kernel, k, radius, initial, delta, source, receiver, dense = loader(row)
    side = row["shape"][0]
    n, ns, nr = side * side, row["tx"], row["rx"]
    if ((S.shape, B.shape, Y.shape, M.shape) != ((nr, n), (n, ns), (nr, ns), (nr, ns))
            or M.dtype != np.bool_ or M.sum() != row["channels"]
            or np.any(Y[~M] != 0) or not M.any(axis=0).all()
            or source.shape != (ns,) or np.unique(source).size != ns
            or receiver.shape != (nr,) or np.unique(receiver).size != nr
            or centers.shape != (n, 2) or initial.shape != (n,)
            or not all(np.isfinite(x).all() for x in (S, B, Y, centers, kernel, initial))
            or not all(np.iscomplexobj(x) for x in (S, B, Y, kernel))):
        raise ValueError(f"Invalid training array contract for {case_id}")
    for array in (S, B, Y, M, centers, kernel, initial, source, receiver):
        array.setflags(write=False)
    if dense is not None:
        dense.setflags(write=False)
    dx = float(np.linalg.norm(centers[1] - centers[0]))
    metadata = dict(row["metadata"], group=row["group"],
                    archive_path=str(row["observation"].relative_to(ROOT)),
                    source_ids_convention="zero-based physical acquisition IDs",
                    native_legacy_diagnostic=native_legacy and row["queue"] in {"r13", "r14"})
    return BlindCase(case_id, row["object_id"], row["queue"], S, B, Y, M, FFTGreen(kernel, side, dense),
                     side, k, dx, radius, centers, tuple(row["bounds"]), initial, delta,
                     source, receiver, row["measured"], metadata)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue")
    args = parser.parse_args()
    print(json.dumps(list_cases(args.queue), ensure_ascii=False, indent=2))
