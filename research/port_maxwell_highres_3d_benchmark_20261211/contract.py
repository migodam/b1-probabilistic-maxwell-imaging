"""Common acquisition and comparison contract for the high-resolution 3D study."""
from pathlib import Path
import json
import os
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_ARTIFACTS = ROOT / ".artifacts" / HERE.name
PARENT = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
sys.path.append(str(PARENT))

from design import loads as switch_loads, time_budget
from network import load, load_transfer

FIT_FREQS = (2.40, 3.00, 3.60, 4.20)
HELD_FREQ = 4.60
FREQUENCIES = (*FIT_FREQS, HELD_FREQ)
TARGETS = ("four_cubes", "eccentric_core_shell", "hollow_cube", "two_cubes",
           "crossed_bars", "graded_shell")
SNRS = (65, 70, 80)
ACTIVE = np.array([0, 4, 8, 12])
PORT_COUNT = 16
N_CODES = 24
SEED = 12111326
METHODS = ("fixed_na", "vvna_free_unweighted", "vvna_passive_cov", "pm_one_stage",
           "ideal_full_array")
BUDGETS = ("fast", "full")
NC = len(FIT_FREQS) * 2 * N_CODES * len(ACTIVE) * (len(ACTIVE) + 1) // 2
UPPER = np.triu_indices(PORT_COUNT)
ACTIVE_UPPER = np.triu_indices(len(ACTIVE))
MATERIAL_BOUNDS = (0., 5.5)


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def packed(s):
    value = s[UPPER]
    return np.r_[value.real, value.imag]


def real_rows(values):
    return np.concatenate((values.real, values.imag), axis=0)


def real_jac(ds):
    return real_rows(ds[UPPER])


def network_from_coordinates(value):
    m = len(UPPER[0])
    upper = value[:m] + 1j * value[m:]
    s = np.zeros((PORT_COUNT, PORT_COUNT), complex)
    s[UPPER] = upper
    s.T[UPPER] = upper
    return s


def coded(s, gamma, *, derivative=False):
    """Raw waves and d(upper waves)/d(upper complex S), using reciprocity."""
    excitation = load_transfer(s, ACTIVE, gamma)
    waves = s[ACTIVE] @ excitation
    if not derivative:
        return waves
    first, last = ACTIVE_UPPER
    i, j = UPPER
    wi = excitation[:, i, :]
    wj = excitation[:, j, :]
    forward = wi[:, :, first] * wj[:, :, last]
    reverse = wj[:, :, first] * wi[:, :, last]
    tangent = forward + reverse * (i != j)[None, :, None]
    return waves, np.transpose(tangent, (0, 2, 1)).reshape(-1, len(i))


def corresponding_real_jac(j):
    v, w = j.real, j.imag
    return np.block([[v, -w], [w, v]])


def held_probe_response(s, gamma):
    """The open-voltage probes receive but draw zero current."""
    return s[PORT_COUNT:, :PORT_COUNT] @ load_transfer(s[:PORT_COUNT, :PORT_COUNT], ACTIVE, gamma)


def take_upper(wave):
    ids = np.triu_indices(wave.shape[-1])
    return wave[..., ids[0], ids[1]].reshape(-1)


def load_states(code, frequency, tolerance=None):
    # 1 dB one-way power insertion loss. The reflected voltage propagates
    # through this pad twice, giving nominal amplitude 10^(-1/10).
    return switch_loads(code, frequency=frequency / 3, ron=2.0, loss=2.0, tolerance=tolerance)


def acquisition_times(snr):
    coded_time = time_budget(len(ACTIVE), N_CODES, snr, "internal", n_blank=6)
    fixed_time = time_budget(len(ACTIVE), 1, snr, "fixed", n_blank=1)
    # This reference simulates one empty sweep with all sixteen transmitters.
    ideal_time = time_budget(PORT_COUNT, 1, snr, "ideal", n_blank=1)
    return {"coded": coded_time, "fixed": fixed_time, "ideal": ideal_time}


def candidate_codebooks(count=12):
    rng = np.random.default_rng(SEED + 1)
    for _ in range(count):
        yield np.column_stack([rng.permutation(np.repeat(np.arange(3), 8))
                               for _ in range(PORT_COUNT - len(ACTIVE))])


def build_design(n, n_truth, artifacts):
    """Choose loads and measure the material tangent using only empty hardware."""
    from scipy import linalg
    from scipy.fft import idctn
    from physics import Fixture

    started = perf_counter()
    fixtures = [Fixture(n, frequency) for frequency in FIT_FREQS]
    empty = np.array([fixture.background_S for fixture in fixtures])
    tested = []
    for index, code in enumerate(candidate_codebooks()):
        quality = []
        for f, s in zip(FIT_FREQS, empty):
            _, jc = coded(s, load_states(code, f), derivative=True)
            j = corresponding_real_jac(jc)
            g = j.T @ j
            ridge = 1e-11 * np.trace(g) / len(g)
            quality.append(float(2 * np.log(np.diag(linalg.cholesky(
                g + ridge * np.eye(len(g)), lower=True, check_finite=False))).sum()))
        tested.append((float(np.mean(quality)), index, code, quality))
    _, index, code, _ = max(tested, key=lambda row: row[0])
    gamma = np.array([load_states(code, f) for f in FREQUENCIES])
    arrays = {"frequency_ghz": FIT_FREQS, "hold_frequency_ghz": HELD_FREQ,
              "codes": code, "gamma": gamma, "background_s": empty, "n": n, "n_truth": n_truth}
    material = {arm: [] for arm in ("coded", "fixed", "ideal")}
    spectra = {}
    block_audits = []
    time_models = acquisition_times(70)
    for i, fixture in enumerate(fixtures):
        freq = FIT_FREQS[i]
        s, ds, _, residual = fixture.evaluate(np.zeros(n**3), jac=True)
        jnet = corresponding_real_jac(coded(s, gamma[i], derivative=True)[1])
        jnet /= time_models["coded"]["thermal_sigma"]
        raw_singular, vt = linalg.svd(jnet, full_matrices=False, check_finite=False)[1:]
        spectra[f"network_{freq:.2f}"] = raw_singular
        raw_rank = int(np.sum(raw_singular > raw_singular[0] * 1e-9))
        block_audits.append({"frequency_GHz": freq, "relative_threshold": 1e-9,
                             "network_real_rank": raw_rank,
                             "network_modes_above_unit_noise_for_unit_norm": int(sum(raw_singular > 1)),
                             "network_condition": float(raw_singular[0] / raw_singular[-1]),
                             "blank_state_residual": residual})
        material["coded"].append((raw_singular[:, None] * vt) @ real_jac(ds))
        material["ideal"].append(real_jac(ds) / time_models["ideal"]["thermal_sigma"])
        ds_active = ds[ACTIVE[:, None], ACTIVE]
        material["fixed"].append(real_rows(ds_active[ACTIVE_UPPER]) / time_models["fixed"]["thermal_sigma"])

    # Check shape-scale directions using the first 4^3 cosine modes defined on
    # the whole ROI, fixed independently of all six object geometries.
    probes = np.zeros((4**3, n, n, n))
    idx = np.unravel_index(np.arange(4**3), (4, 4, 4))
    probes[(np.arange(4**3), *idx)] = 1
    probes = idctn(probes, axes=(1, 2, 3), norm="ortho").reshape(4**3, -1).T
    counts = {}
    for arm, blocks in material.items():
        j = np.concatenate(blocks, axis=0)
        s = linalg.svdvals(j, check_finite=False)
        sc = linalg.svdvals(j @ probes, check_finite=False)
        spectra[f"material_{arm}"], spectra[f"cosine_{arm}"] = s, sc
        counts[arm] = {"material_real_rank_rtol_1e-9": int(sum(s > s[0] * 1e-9)),
                       "material_modes_above_unit_noise_for_unit_norm": int(sum(s > 1)),
                       "material_modes_above_one_percent_peak": int(sum(s > s[0] * .01)),
                       "cosine_modes_above_unit_noise_for_unit_norm": int(sum(sc > 1)),
                       "cosine_min_singular": float(sc[-1]),
                       "max_possible_real_rank": min(n**3, len(s)),
                       "material_unknowns": n**3}
    write_npz(artifacts / "legal" / "design.npz", **arrays)
    write_npz(artifacts / "design_spectra.npz", **spectra)
    summary = {"n": n, "n_truth": n_truth, "timing_s": perf_counter() - started,
               "selected_codebook": index,
               "candidate_codebooks": [{"index": j, "mean_logdet": s, "logdet_by_frequency": a}
                                        for s, j, _, a in tested],
               "network_70db": block_audits, "material_70db": counts,
               "dwell": {snr: acquisition_times(snr) for snr in SNRS}}
    write_json(artifacts / "design_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
