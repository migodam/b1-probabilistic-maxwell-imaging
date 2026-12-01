"""Exact restricted full-wave surfaces, weak probes and physical restarts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg
from scipy.optimize import minimize
from scipy.signal import find_peaks

from design import (AMPLITUDE, EPS0, FINE_H, FREQ, H, NAMES, REAL,
                    SIGMA_LEVELS, SIGMA_RATIO, TRAIN_R, TRAIN_S, fractions,
                    make_waves, material, observation_id, omega)
from observe import B_LEVELS, loss_key, write_json


STRONG_AXIS = np.linspace(0, 2, 61)
WEAK_AXIS = np.linspace(0, 2, 31)
COMPARE = (.15, .60)


def read_training(out, name, key):
    with np.load(out / "observations" / f"{observation_id(name,key)}.npz") as archive:
        return archive["observed"][:, TRAIN_R][:, :, TRAIN_S], archive["noise"][:, TRAIN_R][:, :, TRAIN_S]


def physical_loss_key(sigma):
    if sigma == 0.:
        return "A"
    return next((key for key, val in B_LEVELS.items() if val == sigma), loss_key(sigma))


def restrict(waves, name):
    shape = fractions(waves[0], name)
    ids = np.flatnonzero(np.any(shape != 0, axis=0))
    return [wave.restricted(ids, source_indices=TRAIN_S, receiver_indices=TRAIN_R)
            for wave in waves], shape[:, ids]


def realify(x):
    return np.concatenate((x.real.ravel(), x.imag.ravel()))


def region_solve(op, q, columns=None):
    """Forward and exact directional derivative in the two-region representation."""
    factor = linalg.lu_factor(np.eye(q.size) - op.G*q, check_finite=False)
    total = linalg.lu_solve(factor, op.U, check_finite=False)
    data = AMPLITUDE*(op.S @ (q[:, None]*total))
    if columns is None:
        return data, total
    # With a reciprocal background G^T=G, S(I-diag(q)G)^-1= [ (I-G diag(q))^-1 S^T ]^T.
    receiver_field = linalg.lu_solve(factor, op.S.T, check_finite=False)
    j = AMPLITUDE*np.stack([(receiver_field.T * model[None, :]) @ total for model in columns])
    return data, total, j


def sigma_nodes(weights, frequency, sigma):
    return sigma*(SIGMA_RATIO @ weights) / (omega(frequency)*EPS0)


def surfaces(ops, weights, frequencies, y, sigma, rms):
    """Eliminate strong cells once for each strong contrast, then vary weak cells."""
    xhigh, xweak = weights * REAL[:, None]
    weak_ids = np.flatnonzero(xweak)
    weak_change = xweak[weak_ids]
    sse = np.empty((len(frequencies), len(STRONG_AXIS), len(WEAK_AXIS)))
    energies = np.empty((len(frequencies), len(STRONG_AXIS)))
    check = []
    for i, (f, op) in enumerate(zip(frequencies, ops, strict=True)):
        loss = sigma_nodes(weights, f, sigma)
        ident = np.eye(len(loss))
        subid = np.eye(len(weak_ids))
        right = np.column_stack((op.U, op.G[:, weak_ids]*weak_change))
        for j, a in enumerate(STRONG_AXIS):
            q0 = a*xhigh + 1j*loss
            system = ident - op.G*q0
            solved = linalg.solve(system, right, check_finite=False)
            e0, t = solved[:, :op.U.shape[1]], solved[:, op.U.shape[1]:]
            base = op.S @ (q0[:, None]*e0)
            href = op.S[:, weak_ids]*weak_change + op.S @ (q0[:, None]*t)
            tweak, eweak0 = t[weak_ids], e0[weak_ids]
            for k, b in enumerate(WEAK_AXIS):
                eweak = linalg.solve(subid-b*tweak, eweak0, check_finite=False)
                data = AMPLITUDE*(base + b*(href @ eweak))
                sse[i, j, k] = np.mean(np.abs(data - y[i])**2) / rms**2
                if k == len(WEAK_AXIS)//2:
                    full = e0 + b*(t @ eweak)
                    energies[i, j] = np.sqrt(np.average(np.mean(abs(full)**2, axis=1), weights=weights[0]))
                if j == len(STRONG_AXIS)//2 and k == len(WEAK_AXIS)//2:
                    exact, _ = region_solve(op, xhigh + xweak + 1j*loss)
                    check.append(float(np.max(np.abs(exact-data))))
    if max(check) > 1e-10:
        raise ArithmeticError(f"Weak Schur solve mismatch {max(check):.3g}")
    return sse, energies, max(check)


def surface_stats(obj):
    """Follow steepest normalized eight-neighbor drop from every mesh seed."""
    nx, ny = obj.shape
    downstream = np.empty((nx, ny), int)
    for i in range(nx):
        for j in range(ny):
            best, choice = 0., i*ny+j
            for ii in range(max(0, i-1), min(nx, i+2)):
                for jj in range(max(0, j-1), min(ny, j+2)):
                    distance = np.hypot(STRONG_AXIS[i]-STRONG_AXIS[ii], WEAK_AXIS[j]-WEAK_AXIS[jj])
                    if distance == 0:
                        continue
                    descent = (obj[i,j]-obj[ii,jj])/distance
                    if descent > best:
                        best, choice = descent, ii*ny+jj
            downstream[i,j] = choice
    labels = np.arange(nx*ny)
    path = downstream.ravel()
    for index in np.argsort(obj.ravel()):
        if index != path[index]:
            labels[index] = labels[path[index]]
    unique, counts = np.unique(labels, return_counts=True)
    minima = []
    for root, count in zip(unique, counts, strict=True):
        i, j = divmod(root, ny)
        a, b = STRONG_AXIS[i], WEAK_AXIS[j]
        minima.append({"a": float(a), "b": float(b), "objective": float(obj[i,j]),
                       "near_truth": near((a,b)), "share": float(count/labels.size),
                       "boundary": bool(i in (0,nx-1) or j in (0,ny-1))})
    minima.sort(key=lambda row: row["objective"])
    share = sum(row["share"] for row in minima if row["near_truth"])
    return {"minima": minima, "true_share": share,
            "far_minima": sum(not row["near_truth"] for row in minima),
            "interior_far": sum(not row["near_truth"] and not row["boundary"] for row in minima)}, labels.reshape(nx,ny)


def near(x):
    return bool(abs(x[0]-1) <= .15 and abs(x[1]-1) <= .25)


def objective(ops, weights, frequencies, y, sigma, rms):
    directions = weights*REAL[:, None]
    losses = [sigma_nodes(weights, f, sigma) for f in frequencies]
    size = y.size
    def fun(x):
        sse = 0.
        grad = np.zeros(2)
        for op, datum, loss in zip(ops, y, losses, strict=True):
            d, _, jac = region_solve(op, x @ directions + 1j*loss, directions)
            error = d-datum
            sse += np.vdot(error, error).real
            grad += 2*np.real(jac.reshape(2,-1).conj() @ error.ravel())
        return sse/(rms**2*size), grad/(rms**2*size)
    return fun


def descent(fun, seed, maxfun):
    solved = minimize(fun, seed, jac=True, method="L-BFGS-B", bounds=((0,2),(0,2)),
                      options={"maxfun": maxfun, "maxiter": maxfun, "maxls": 12,
                               "ftol": 1e-13, "gtol": 1e-10})
    return solved.x, {"x": solved.x.tolist(), "objective": float(solved.fun),
                      "success": bool(solved.success), "calls": int(solved.nfev),
                      "stop": str(solved.message)}


def audit_minima(ops, weights, frequencies, y, sigma, rms, minima):
    fun = objective(ops, weights, frequencies, y, sigma, rms)
    rows = []
    for item in minima:
        seed = (item["a"], item["b"])
        _, stats = descent(fun, seed, 38)
        stats.update({"start": seed, "discrete_share": item["share"], "near_truth": near(stats["x"])})
        rows.append(stats)
    return rows


def probes(ops, weights, frequencies, sigma, noise_rms):
    per_f, strong_j, weak_j = [], [], []
    for i, (f, op) in enumerate(zip(frequencies, ops, strict=True)):
        loss = sigma_nodes(weights, f, sigma)
        q = REAL @ weights + 1j*loss
        directions = np.array([weights[0]*REAL[0], 1j*weights[0]*.15/(omega(f)*EPS0), weights[1]*REAL[1]])
        d, field, jac = region_solve(op, q, directions)
        missing_real, _ = region_solve(op, q-REAL[1]*weights[1])
        missing_all, _ = region_solve(op, q-(REAL[1]+1j*sigma*SIGMA_RATIO[1]/(omega(f)*EPS0))*weights[1])
        sm = np.column_stack([realify(j) for j in jac[:2]])
        wk = realify(jac[-1])
        seg = wk - sm @ linalg.lstsq(sm, wk, check_finite=False)[0]
        per_f.append({"f_ghz": float(f), "weak_real_rms_over_noise": float(np.sqrt(np.mean(abs(d-missing_real)**2))/noise_rms),
                      "weak_full_rms_over_noise": float(np.sqrt(np.mean(abs(d-missing_all)**2))/noise_rms),
                      "weak_conditional_rms_over_noise": float(np.linalg.norm(seg)/np.sqrt(d.size)/noise_rms),
                      "weak_white_norm": float(np.linalg.norm(seg)*np.sqrt(2)/noise_rms),
                      "weak_conditional_fraction": float(np.linalg.norm(seg)/np.linalg.norm(wk)),
                      "weak_local_field": float(np.sqrt(np.average(np.mean(abs(field)**2, axis=1), weights=weights[1]))),
                      "port_rms": float(np.sqrt(np.mean(abs(d)**2)))})
        strong_j.append(sm)
        weak_j.append(wk)
    st, wk = np.vstack(strong_j), np.concatenate(weak_j)
    keep = wk - st @ linalg.lstsq(st, wk, check_finite=False)[0]
    return {"freq": per_f, "band_retained": float(np.linalg.norm(keep)/np.linalg.norm(wk)),
            "band_white_norm": float(np.linalg.norm(keep)*np.sqrt(2)/noise_rms),
            "band_conditional_rms_over_noise": float(np.linalg.norm(keep)/np.sqrt(wk.size/2)/noise_rms)}


def phase_summary(ops, weights, frequencies, y, sigma, reference, noise_rms, expensive=True):
    obj, gain, check = surfaces(ops, weights, frequencies, y, sigma, reference)
    high, labels = surface_stats(obj[-1])
    band, labels_band = surface_stats(np.mean(obj, axis=0))
    if expensive:
        high["verified_minima"] = audit_minima(ops[-1:], weights, frequencies[-1:], y[-1:], sigma,
                                               reference, high["minima"])
        band["verified_minima"] = audit_minima(ops, weights, frequencies, y, sigma, reference, band["minima"])
    result = {"near_truth_definition": "|a-1|<=0.15, |b-1|<=0.25", "sigma": float(sigma),
              "high": high, "band": band, "probes": probes(ops, weights, frequencies, sigma, noise_rms),
              "max_internal_gain_f": np.max(gain, axis=1).tolist(),
              "truth_internal_gain_f": gain[:,len(STRONG_AXIS)//2].tolist(), "schur_max_abs": check}
    return result, {"obj": obj, "gain": gain, "labels_high": labels, "labels_band": labels_band}


def vacuum_attenuation(waves, sigma):
    n = np.sqrt(1+REAL[0])
    k0 = np.array([wave.k0 for wave in waves])
    imk = k0*np.imag(np.sqrt(1+REAL[0]+1j*sigma/(omega(FREQ)*EPS0)))
    return imk/n


def frequency_scan(out, name):
    """Measure cavity energy and collect local maxima in the lossless response."""
    centers = {"closed_shell": (-.014, .002), "open_cavity": (.009, -.006)}
    cx, cy = centers[name]
    band = np.linspace(.5, 3., 26)
    values = np.empty((3, len(band), 2))
    levels = (0., .15, .60)
    for i, f in enumerate(band):
        wave = make_waves(frequencies=[f])[0]
        w = fractions(wave, name)
        x, y = wave.xy.T
        air = ((x-cx)**2+(y-cy)**2 < .052**2) & (np.sum(w,axis=0)==0)
        for j, sigma in enumerate(levels):
            _, field, _ = wave.solve(material(f,sigma)@w, source_indices=TRAIN_S, receiver_indices=TRAIN_R)
            energy = np.mean(abs(field)**2,axis=1)
            values[j,i] = np.mean(energy[air]), np.average(energy,weights=w[0])
    index, properties = find_peaks(values[0,:,0], prominence=.12)
    peaks = [{"frequency_ghz": float(band[i]), "prominence": float(p),
              "air_cavity_intensity_by_sigma": values[:,i,0].tolist(),
              "wall_intensity_by_sigma": values[:,i,1].tolist()}
             for i,p in zip(index,properties["prominences"],strict=True)]
    path = out/"basins"/f"{name}_resonance.json"
    write_json(path,{"f_ghz":band.tolist(),"sigma_sm":list(levels),"intensity":values.tolist(),
                     "columns":["cavity_air","strong_region"],"prominence_gate":.12,"peaks":peaks})
    print(f"{name}: {len(peaks)} lossless air-field peaks",flush=True)


def continuation(name, out, ops_physical, ops_virtual, weights, waves_half, sigma, reference):
    data, _ = read_training(out, name, "A")
    high = FREQ[-1:]
    reference_fun = objective(ops_physical[-1:], weights, high, data[-1:], 0., reference)
    half_fun = objective(waves_half, weights, high, data[-1:], 0., reference)
    virtual_fun = objective(ops_virtual[-1:], weights, high, data[-1:], 0., reference)
    starts = [(float(a), float(b)) for a in (.05,.45,.85,1.25,1.75) for b in (.10,.55,1.,1.45,1.90)]
    rows = []
    for seed in starts:
        track = {}
        for arm, funcs in (("original", (reference_fun,)*3),
                           ("virtual_to_original", (virtual_fun, half_fun, reference_fun))):
            x = np.array(seed)
            trace = []
            for fun in funcs:
                x, result = descent(fun, x, 30)
                trace.append(result)
            track[arm] = {"end": x.tolist(), "near_truth": near(x),
                          "physical_objective": trace[-1]["objective"], "trace": trace}
        rows.append({"seed": seed, **track})
    return {"sigma_reference_sm": sigma, "bands_ghz": high.tolist(), "budget": "3x30 nominal calls",
            "restarts": rows, "counts": {arm: sum(row[arm]["near_truth"] for row in rows)
                                        for arm in ("original", "virtual_to_original")}}


def equal_work_restarts(out, name):
    """Spend the virtual path's actual evaluation count on direct restarts."""
    class CallCap(Exception):
        pass

    frequencies = FREQ[-1:]
    ops, weights = restrict(make_waves(frequencies=frequencies), name)
    data, _ = read_training(out,name,"A")
    ref = json.loads((out/"acquisition.json").read_text())["reference_rms"]
    physical = objective(ops,weights,frequencies,data[-1:],0.,ref)
    tags = ("B_mid","B_high") if name in ("closed_shell","open_cavity") else ("B_mid",)
    offsets = np.array([[0,0],[.31,.19],[-.31,-.19],[.62,-.29],[-.62,.29],
                        [.84,.41],[-.84,-.41],[.13,-.53],[-.13,.53]])
    for tag in tags:
        directory = out/"basins"
        result = json.loads((directory/f"{name}_virtual_{tag}.json").read_text())
        rows = []
        for row in result["homotopy"]["restarts"]:
            cap = sum(step["calls"] for step in row["virtual_to_original"]["trace"])
            used, best_val, best_x = 0, np.inf, None
            def charged(x):
                nonlocal used, best_val, best_x
                if used >= cap:
                    raise CallCap
                value, grad = physical(x)
                used += 1
                if value < best_val:
                    best_val, best_x = value, x.copy()
                return value,grad
            for offset in offsets:
                try:
                    seed = np.clip(np.asarray(row["seed"])+offset,0,2)
                    descent(charged,seed,cap)
                except CallCap:
                    break
            rows.append({"seed":row["seed"],"end":best_x.tolist(),"near_truth":near(best_x),
                         "physical_objective":float(best_val),"actual_calls":used,"cap":cap})
        write_json(directory/f"{name}_direct_work_{tag}.json",{
            "restarts":rows,"counts":sum(row["near_truth"] for row in rows),
            "actual_calls":sum(row["actual_calls"] for row in rows),
            "caps":sum(row["cap"] for row in rows),"shift_sequence":offsets.tolist()})
        print(f"{name} {tag} direct at virtual work: {sum(r['near_truth'] for r in rows)}/{len(rows)}",flush=True)


def run(out, name, mode, fine):
    start = perf_counter()
    acquire = json.loads((out / "acquisition.json").read_text())
    reference, noise_rms = acquire["reference_rms"], acquire["noise_complex_rms"]
    step = FINE_H if fine else H
    waves = make_waves(step=step)
    ops, weights = restrict(waves, name)
    directory = out / "basins"
    directory.mkdir(parents=True, exist_ok=True)
    if mode == "loss":
        selected = (0., .03, .075, .15, .60) if fine else SIGMA_LEVELS
        for sigma in selected:
            key = physical_loss_key(sigma)
            tag = "_h50" if fine else ""
            path = directory / f"{name}_{key}{tag}.json"
            if path.exists():
                continue
            if fine:
                _, noise = read_training(out, name, key)
                data = np.array([region_solve(op, material(f, sigma) @ weights)[0]
                                 for f,op in zip(FREQ, ops, strict=True)])+noise
            else:
                data, _ = read_training(out, name, key)
            result, arrays = phase_summary(ops, weights, FREQ, data, sigma, reference, noise_rms,
                                           expensive=(not fine and sigma in (0., .15, .60)))
            result["h_m"] = step
            result["wall_since_start_s"] = perf_counter()-start
            np.savez_compressed(path.with_suffix(".npz"), strong_axis=STRONG_AXIS, weak_axis=WEAK_AXIS, **arrays)
            write_json(path, result)
            print(f"{name} {key}{tag} false minima(3G/band)={result['high']['far_minima']}/{result['band']['far_minima']} "
                  f"true basin(3G)={result['high']['true_share']:.3f}, weak real Δ/noise={result['probes']['freq'][-1]['weak_real_rms_over_noise']:.3g}", flush=True)
    else:
        _, noise = read_training(out, name, "A")
        selected = COMPARE if name in ("closed_shell", "open_cavity") else (.15,)
        for sigma in selected:
            key = physical_loss_key(sigma)
            path = directory / f"{name}_virtual_{key}.json"
            if path.exists():
                continue
            alphas = vacuum_attenuation(waves, sigma)
            vwaves = make_waves(step=step, alphas=alphas)
            vops, _ = restrict(vwaves, name)
            dvirtual = np.array([region_solve(op, REAL @ weights)[0] for op in vops])
            _, loss_noise = read_training(out, name, key)
            dloss, _ = read_training(out, name, key)
            data, _ = read_training(out, name, "A")
            result, arrays = phase_summary(vops, weights, FREQ, dvirtual + noise, 0., reference, noise_rms,
                                           expensive=(sigma == .15))
            middle, _ = restrict(make_waves(step=step, alphas=alphas[-1:]*.5, frequencies=FREQ[-1:]), name)
            result.update({"matched_physical_sigma_sm": sigma, "alpha_np_m": alphas.tolist(),
                           "background_oneway_10cm": np.exp(-.10*alphas).tolist(),
                           "port_mismatch_rms_over_noise_by_f": (np.sqrt(np.mean(np.abs(dvirtual - (dloss-loss_noise))**2,
                                                                                  axis=(1,2)))/noise_rms).tolist(),
                           "lossless_port_mismatch_rms_over_noise_by_f": (np.sqrt(np.mean(np.abs(dvirtual - (data-noise))**2,
                                                                                           axis=(1,2)))/noise_rms).tolist(),
                           "homotopy": continuation(name, out, ops, vops, weights, middle, sigma, reference),
                           "wall_since_start_s": perf_counter()-start})
            np.savez_compressed(path.with_suffix(".npz"), strong_axis=STRONG_AXIS, weak_axis=WEAK_AXIS,
                                virtual_clean=dvirtual, virtual_noise=noise, virtual_data=dvirtual+noise, **arrays)
            write_json(path, result)
            print(f"{name} {key} virtual 3G true basin={result['high']['true_share']:.3f}; "
                  f"{result['homotopy']['counts']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--name", choices=NAMES, required=True)
    parser.add_argument("--mode", choices=("loss", "virtual", "resonance", "direct-work"), required=True)
    parser.add_argument("--fine", action="store_true")
    options = parser.parse_args()
    if options.mode == "resonance":
        frequency_scan(options.out, options.name)
    elif options.mode == "direct-work":
        equal_work_restarts(options.out, options.name)
    else:
        run(options.out, options.name, options.mode, options.fine)
