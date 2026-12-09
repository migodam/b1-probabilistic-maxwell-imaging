"""4 GHz PCB, normalized PEC Maxwell fixture, and paired 5+1 acquisition."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PEC = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
PCB = HERE.parent / "port_maxwell_hardware_bench_20261209"
WORK = ROOT / ".artifacts" / HERE.name / "imaging"
EVIDENCE = HERE / "evidence"
sys.path[:0] = [str(PEC), str(PCB)]

from calibration import embedded
from bench import STATES, get_ideal
from circuit_twin import C0, CORNERS, external_loads, feed, make_board
from design import HARDWARE_FREQUENCY_HZ, MAIN_RON, loads, wave_noise
from network import load, upper, z_to_s
from touchstone_io import cascade_s, s_to_y, sym, y_to_s


F_HZ = 4e9
P = 2
K = 30
SEED = 20261209023
NOISE = {"pcb": 1e-4, "low": 1e-5}  # Complex RMS per independent receiver.
FIT = {"x0": .12, "bounds": (0., 4.), "prior": .75, "smooth_prior": .55,
       "max_nfev": 80, "max_seconds": 30.}
CAPACITORS = (0, 2, 5, 10, 20, 40, 60, 100)
DRIFT_PCT = (.1, .2, .5, 1.)
HOLD_STATES = (4, 3, 4)  # Experiment 4 X1/RING, X2/LABEL, X3/RING.
CONTROL_CASES = ("zero", "cap_002", "cap_020", "cap_100", "pure_10", "parent_10", "joint_020_p02")


def cases():
    yield "zero", "zero", 0, 0., "none"
    for cap in CAPACITORS[1:]:
        yield f"cap_{cap:03d}", "cap", cap, 0., "none"
    for family in ("pure", "parent"):
        for pct in DRIFT_PCT:
            yield f"{family}_{int(pct * 10):02d}", family, 0, pct, family
    for cap, pct in ((2, .1), (10, .2), (20, .2)):
        yield f"joint_{cap:03d}_p{int(pct * 10):02d}", "joint", cap, pct, "parent"


def save_npz(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def write_json(path, content):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def boards(cap_ff=0, pct=0., drift_kind="none"):
    """Use parent stamp equations for both one-parameter and parent drift."""
    f = np.array([F_HZ])
    ratio = pct / 100.
    corner = CORNERS["nominal"]
    if drift_kind == "pure":
        # Scale the base on-contact R only. Fixed +0.18 Ω skin term, Coff,
        # packages, lines and all resistors retain the exact nominal values.
        corner = replace(corner, ron_ohm=corner.ron_ohm * (1 + ratio))
    shift = ratio if drift_kind == "parent" else 0.
    # Match experiment 4 boards(): deterministic state-address jitter at δ/4.
    return np.stack([make_board(f, P, state, corner, bypass_ff=cap_ff, drift=shift,
                               jitter=shift / 4, seed=17 * j)[0] for j, state in enumerate(STATES)])


def q_admittance(s, active, gamma):
    # Maxwell's published VIE and load stamps use e^(-iωt). The PCB twin
    # uses e^(+iωt). Conjugate the entire loaded S before the 50 Ω Cayley map.
    wave, _ = load(s, active, gamma)
    return sym(s_to_y(wave.conj()))


def pcb_wave(feeder, board, u):
    return sym(cascade_s(feeder, y_to_s(embedded(board, u))))


def all_states(board, u):
    return np.stack([embedded(state, u) for state in board], axis=-3)


def relative_bank(value):
    return value - value[..., :1, :, :]


def off_noise(rng, n_objects):
    return np.stack([wave_noise(rng, K, P) for _ in range(n_objects)]) / np.sqrt(2)


def anchor_noise(rng, n_objects):
    return np.stack([np.stack([wave_noise(rng, len(STATES), P) for _ in range(K)])
                     for _ in range(n_objects)]) / np.sqrt(2)


def fro_rel(error, reference):
    return np.linalg.norm(error, axis=(-2, -1)) / np.maximum(np.linalg.norm(reference, axis=(-2, -1)), 1e-30)


def acquire(work=WORK, evidence=EVIDENCE):
    started = perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    spec = list(cases())
    with np.load(PEC / "evidence" / "legal_3d.npz", allow_pickle=False) as public:
        s_bg = z_to_s(public["z_empty_fine"])[0]
        z_offset = public["z_empty_fine"] - public["z_empty_coarse"]
        active, codes = public["p2_active"], public["p2_code"][:K]
        ids = public["objects"]
    with np.load(PEC / "evidence" / "sealed_3d.npz", allow_pickle=False) as hidden:
        s_target, s_dev = hidden["s_train_clean"], z_to_s(hidden["zdev_ref"])[0]
        dev_coarse = z_to_s(hidden["zdev_coarse"] + z_offset)[0]
    gamma = loads(codes, frequency=F_HZ / HARDWARE_FREQUENCY_HZ, ron=MAIN_RON)
    u_bg = q_admittance(s_bg, active, gamma)
    u_target = np.stack([q_admittance(s, active, gamma) for s in s_target])
    u_dev, u_dev_coarse = (q_admittance(s, active, gamma) for s in (s_dev, dev_coarse))
    board_old = boards()
    standard = relative_bank(all_states(board_old, np.eye(P)))
    f = np.array([F_HZ])
    feeder = feed(f, P, setup=1)[0]
    external = np.stack([item[0] for item in external_loads(f, P).values()])
    rng = np.random.default_rng(SEED)
    eta_blank = anchor_noise(rng, len(ids))
    eta_target = off_noise(rng, len(ids))
    eta_full = np.stack([wave_noise(rng, 1, len(s_bg))[0] for _ in ids]) / np.sqrt(2)
    eta_hold = np.stack([np.stack([wave_noise(rng, len(HOLD_STATES), P) for _ in range(K)]) for _ in ids]) / np.sqrt(2)
    blank, target, held, transfer, termination, char = [], [], [], [], [], []
    coupon_transfer, coupon_termination, hold_state_variation = [], [], []
    actual_off = []
    for _, _, cap, pct, shift in spec:
        physical = boards(cap, pct, shift)
        char.append(relative_bank(all_states(physical, u_bg)))
        blank.append(np.stack([pcb_wave(feeder, board, u_bg) for board in physical], axis=1))
        target.append(pcb_wave(feeder, physical[0], u_target))
        hold = np.stack([pcb_wave(feeder, physical[state], u_target + added)
                         for state, added in zip(HOLD_STATES, external, strict=True)], axis=2)
        held.append(hold)
        t0 = embedded(physical[0], u_target[..., None, :, :] + external)
        t1 = np.stack([embedded(physical[state], u_target + added)
                       for state, added in zip(HOLD_STATES, external, strict=True)], axis=2)
        transfer.append(fro_rel(char[-1][:, 1:] - standard[1:], standard[1:]))
        term_delta = t1 - t0
        termination.append(fro_rel(term_delta - standard[list(HOLD_STATES)], standard[list(HOLD_STATES)]))
        coupon = relative_bank(all_states(boards(cap_ff=cap), np.eye(P)))
        coupon_transfer.append(fro_rel(char[-1][:, 1:] - coupon[1:], coupon[1:]))
        coupon_termination.append(fro_rel(term_delta - coupon[list(HOLD_STATES)], coupon[list(HOLD_STATES)]))
        at_bg = char[-1][:, list(HOLD_STATES)]
        hold_state_variation.append(fro_rel(term_delta - at_bg, coupon[list(HOLD_STATES)]))
        actual_off.append(physical[0])
    blank, target, held = map(np.stack, (blank, target, held))
    noise_levels = np.array(list(NOISE.values()))
    noisy_blank = blank[None, :, None] + noise_levels[:, None, None, None, None, None, None] * eta_blank[None, None]
    noisy_target = target[None] + noise_levels[:, None, None, None, None, None] * eta_target[None, None]
    q_clean = np.stack([load(s, active, gamma)[0] for s in s_target])
    q_noisy = q_clean[None] + noise_levels[:, None, None, None, None] * eta_target[None]
    full_noisy = s_target[None] + noise_levels[:, None, None, None] * eta_full[None]
    model_sigma = float(np.sqrt(np.mean(np.abs(upper(pcb_wave(feeder, board_old[0], u_dev)
                                                    - pcb_wave(feeder, board_old[0], u_dev_coarse))) ** 2) / 2))
    bare_encode = load(s_dev, active, gamma)[0] - load(dev_coarse, active, gamma)[0]
    q_model_sigma = float(np.sqrt(np.mean(np.abs(upper(bare_encode)) ** 2) / 2))
    full_model_sigma = float(np.sqrt(np.mean(np.abs(upper(s_dev - dev_coarse)) ** 2) / 2))
    save_npz(work / "imaging_legal.npz", blank=noisy_blank, target=noisy_target, active=active, codes=codes,
             gamma=gamma, case=np.asarray([entry[0] for entry in spec]), ids=ids, noise_id=np.asarray(list(NOISE)),
             standards=standard, standards_seed=get_ideal(standard), old_board=board_old[0], u_bg=u_bg,
             z_offset=z_offset, pcb_model_sigma=model_sigma, q_model_sigma=q_model_sigma,
             full_model_sigma=full_model_sigma, q_reference=q_noisy, full_reference=full_noisy, external=external,
             s_bg=s_bg, stale_feeder=feed(f, P, setup=0)[0])
    save_npz(work / "imaging_characterized_control.npz", board=np.stack(actual_off), standards=np.stack(char))
    save_npz(work / "imaging_sealed.npz", target_clean=target, external_clean=held,
             external_noisy=held[None] + noise_levels[:, None, None, None, None, None, None] * eta_hold[None, None],
             blank_clean=blank, u_target=u_target, q_clean=q_clean, full_clean=s_target,
             load_bg_rel=np.stack(transfer), load_hold_rel=np.stack(termination),
             coupon_load_bg_rel=np.stack(coupon_transfer), coupon_load_hold_rel=np.stack(coupon_termination),
             background_to_hold_state_rel=np.stack(hold_state_variation),
             eta_target=eta_target, eta_blank=eta_blank, eta_external=eta_hold, eta_full=eta_full)
    write_json(evidence / "imaging_contract.json", {
        "frequency_hz": F_HZ, "holdout_frequency_hz": 1.12 * F_HZ, "lambda_0_metres": C0 / F_HZ,
        "material_cube_metres": .24 * C0 / F_HZ, "case_fields": ["label", "family", "cap_ff", "drift_pct", "drift_kind"],
        "cases": spec, "control_cases": CONTROL_CASES, "active_ports_zero_indexed": active.tolist(), "patterns": K,
        "noise_complex_rms": NOISE, "seed": SEED, "stop": FIT, "physical_modes": 12, "mesh_truth": 9, "mesh_fit": 6,
        "calibration_states": list(STATES), "target_states": ["off"], "hold_external_states": list(HOLD_STATES),
        "acquired_source_visits_per_case": K * (len(STATES) + 1) * P,
        "model_sigma_per_real": {"pcb": model_sigma, "q": q_model_sigma, "full": full_model_sigma},
        "parent_objects": ids.tolist(), "seconds": perf_counter() - started,
    })
    print(f"acquired {len(spec)} cases × {len(ids)} objects × {len(NOISE)} noise modes in {perf_counter() - started:.2f} s", flush=True)


if __name__ == "__main__":
    acquire()
