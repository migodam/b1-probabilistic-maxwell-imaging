"""Audit support packing, full-grid FFT residual, reciprocity and real-parameter adjoint.

Uses only the sealed predictions, calibration and design keys. It never reads measured
targets or nominal shapes. Verification is separate from the 210 second trajectories.
"""
import argparse
from time import perf_counter
from pathlib import Path

from pair import (DEFAULT_ONLINE, DEFAULT_WORK, HERE, TARGETS, ARMS, WIDTH, Calibration, Frequency,
                 np, wave_number, Kernel3, json, setup, restrict)
N=24
from score import check_all, write_csv


def norm(x):
    return float(np.linalg.norm(x.ravel()))


def ratio(x, y):
    return norm(x) / max(norm(y), np.finfo(float).tiny)


def tangent(geometry, cal):
    # Geometry-only synthetic PP test checks entry of new voxels into the working set.
    keys = np.array([[5500, tx, polar, rx, 0] for tx in [0, 40, 160, 200]
                     for polar in [30, 75, 120] for rx in range(0, 360, 30)])
    eng = Frequency(geometry, cal, keys)
    rng = np.random.default_rng(29781)
    x = np.zeros((N,)*3)
    w = np.sort(rng.choice(x.size, 130, replace=False))
    x.ravel()[w[::2]] = rng.uniform(.05, 1.3, len(w[::2]))
    p = eng.port
    s = eng.audit(x)
    tx, rx, e = eng.fields(x, w, s)
    v = rng.normal(size=len(w))
    u = rng.normal(size=len(keys)) + 1j*rng.normal(size=len(keys))
    gain = eng.inst
    def push(q):
        return gain.map_wave(q, p.pol)
    jv = push(p.jv(tx, rx, v))
    adj = p.jh(tx, rx, eng.pull(u, 1.)).real
    pairing = abs((np.vdot(u, jv).real - v @ adj)) / (norm(u)*norm(jv))
    # Infinitesimal signed perturbations are only a derivative check, never fit candidates.
    d = np.zeros_like(x)
    d.ravel()[w] = v
    h = 1e-5
    diff = (push(eng.audit(x+h*d)[2])-push(eng.audit(x-h*d)[2]))/(2*h)
    g = eng.green(w,w)
    # FP64 physical solve on every site of W, including cells that are zero at x.
    def exact(z):
        chi = np.repeat(z.ravel()[w],3)[:,None]
        mat = np.eye(len(chi))-chi*g
        incoming = restrict(p.rx_incident,w).T
        current = np.linalg.solve(mat,chi*incoming)
        rectangle = current.T @ restrict(p.tx_incident,w).T
        return push(p.rx_scale*rectangle[p.receive_rows,p.source_rows])
    diff64 = (exact(x+h*d)-exact(x-h*d))/(2*h)
    return dict(synthetic_tangent_relative_l2=ratio(diff-jv, jv), adjoint_duality_gap=pairing,
                linearization_residual=e,fp64_difference_vs_mixed_jv=ratio(diff64-jv,jv),
                mixed_wave_vs_fp64=ratio(push(s[2])-exact(x),exact(x)))


def replay(path, step, geometry, cal):
    start = perf_counter()
    with np.load(path/f"step{step:02d}.npz") as packet:
        x = packet["x"]
    with np.load(path/f"held{step:02d}.npz") as packet:
        rows = (packet["keys"][:, 0] == 7500)
        keys, y = packet["keys"][rows], packet["waveform"][rows]
    eng = Frequency(geometry, cal, keys)
    p = eng.port
    s = eng.audit(x)
    if s[1] is None:
        return dict(wave_gap=ratio(y, y), fft_residual=0., elapsed_s=perf_counter()-start)
    # Reinsert the solved currents into the entire grid in the parent Kernel3.apply layout.
    kernel = Kernel3(N, side=WIDTH, k=wave_number(7500))
    ids = np.flatnonzero(x)
    count = len(p.rx_keys)
    j = np.zeros((x.size, 3, count), dtype=complex)
    j[ids] = s[1].reshape(len(ids), 3, count)
    mat = np.repeat(x.ravel(), 3)[:, None]
    incoming = p.rx_incident.reshape(count, 3, -1).transpose(2, 1, 0)
    rhs = mat * incoming.reshape(x.size*3, -1)
    flat = j.reshape(x.size*3, -1)
    residual = []
    for index in range(0, count, 3):
        b = slice(index, index+3)
        defect = rhs[:, b]-flat[:, b]+mat*kernel.apply(flat[:, b])
        residual.extend(np.linalg.norm(defect, axis=0) / np.linalg.norm(rhs[:, b], axis=0))
    z = p.reciprocal_wave(j.transpose(2, 1, 0).reshape(p.rx_incident.shape))
    paired = {tuple(k[:4]): val for k, val in zip(keys, z, strict=True) if k[4] == 0}
    auxiliary = np.array([paired[tuple(k[:4])] for k in keys])
    predicted = eng.inst.map_wave(z, keys[:, 4], auxiliary)
    return dict(wave_gap=ratio(predicted-y, y), fft_residual=max(residual),
                elapsed_s=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--online", type=Path, default=DEFAULT_ONLINE)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    start = perf_counter()
    check_all(args.work)
    setup("cpu")
    cal = Calibration.load(args.online / "calibration.json")
    geometry = cal.geometry(N, WIDTH)
    test = tangent(geometry, cal)
    report = []
    for target in TARGETS:
        for arm in ARMS:
            path = args.work / target / arm
            step = json.loads((path/"sealed.json").read_text())["primary"]
            forward = replay(path, step, geometry, cal)
            report.append(dict(target=target, arm=arm, step=step, **forward, **test))
    write_csv(args.out/"verification.csv", report)
    print("physics verification seconds", perf_counter()-start)


if __name__ == "__main__":
    main()
