"""Retrospective Fresnel four-arm test with immutable train/held physical roles."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter, label
from scipy.optimize import minimize
from scipy.special import hankel1, j1
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ART = ROOT / ".artifacts"
CAYLEY = ART / "operator_fixedpoint_isp_20261202/gate1"
RESTORE = ART / "va_cie_tap_20261201/part1_current_space/fresnel_restore"
sys.path[:0] = [str(CAYLEY), str(RESTORE)]
from exact import Ports, norm2
from prepare import load
from r8_acquisition import incident_fit, load_file, operators
from run import Monitor, SETTINGS, TV_WEIGHT, _PhysicalFailure, _Timer, _WallLimit, inherited_cie, tv
from track4_masks import deduplicate, edge_keys, edge_set

SPECIMENS = ("FoamDielIntTM", "FoamTwinDielTM")
FOLDS = (0, 1, 2)
BANDS = (2, 4)
ARMS = ("dbim_tv", "soft_cie", "background_dbim", "ve")
FOLD_KEYS = ("source_only", "receiver_only", "double")
SIDE, WIDTH = 32, .2
STAGE1_STEPS = 4
DEFAULT_BUDGET = 22.


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def registry():
    return [(specimen, fold, f"{specimen}__fold{fold}") for specimen in SPECIMENS for fold in FOLDS]


def rectangle(mask):
    """Largest complete train rectangle with at least two source columns."""
    candidates = []
    for k in range(2, mask.shape[1] + 1):
        for sources in itertools.combinations(range(mask.shape[1]), k):
            rows = np.flatnonzero(mask[:, sources].all(axis=1))
            candidates.append((len(rows)*k, k, sources, rows))
    _, _, sources, rows = max(candidates, key=lambda x: (x[0], x[1], tuple(-n for n in x[2])))
    if not len(rows):
        raise ValueError("No observed rectangle for coherent mixing")
    return rows, np.asarray(sources)


def folds_mask(y, angles, fold):
    tx_held = np.arange(len(angles)) % 3 == fold
    rx = np.arange(len(y))
    rx_held = ((rx % 9 == (3*fold+1)) | np.isin(rx, angles[tx_held])) & ~np.isin(rx, angles[~tx_held])
    train = np.isfinite(y) & (~rx_held[:, None]) & (~tx_held[None, :])
    keys = edge_keys(angles, rx, True)
    # Keep both actual train samples when independently recorded in the same split.
    # Evaluate each unordered edge only once, and exclude all training edges from holds.
    forbidden = edge_set(keys, train)
    roles = {"double": (rx_held, tx_held), "source_only": (~rx_held, tx_held),
             "receiver_only": (rx_held, ~tx_held)}
    result = {"train_mask": train}
    for key, (r, s) in roles.items():
        result[key] = deduplicate(np.isfinite(y) & r[:, None] & s[None, :], keys, forbidden)
        assert result[key].any()
        assert not (edge_set(keys, result[key]) & forbidden)
        forbidden |= edge_set(keys, result[key])
    return result


def prepare_observations():
    raw_root = ROOT / "research/delegated/a2_literature/data/2005_iop_21_6_S09"
    for kind in ("online", "offline"):
        (HERE / kind).mkdir(exist_ok=True)
    records = []
    for specimen in SPECIMENS:
        for f in BANDS:
            _, raw_y, incident = load_file(raw_root / f"{specimen}.exp", f)
            tx = np.flatnonzero(np.isfinite(raw_y).any(axis=0))
            y, incident = raw_y[:, tx], incident[:, tx]
            angles = (360*tx/len(tx)).astype(int)
            degrees_to_xy = lambda a: 1.67*np.c_[np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))]
            tx_xy, rx_xy = degrees_to_xy(angles), degrees_to_xy(np.arange(len(y)))
            h = WIDTH/SIDE
            axis = (np.arange(SIDE)+.5)*h-WIDTH/2
            yy, xx = np.meshgrid(axis, axis, indexing="ij")
            centers = np.c_[xx.ravel(), yy.ravel()]
            k = 2*np.pi*f*1e9/299792458.
            response = operators(centers, tx_xy, rx_xy, h, k, dense=False)
            B, cal, _ = incident_fit(incident, tx_xy, rx_xy, centers, k)
            off = np.arange(1-SIDE,SIDE)
            dy, dx = np.meshgrid(off, off, indexing="ij")
            d = h*np.hypot(dx,dy)
            d[SIDE-1,SIDE-1] = h
            ka = k*response["radius"]
            g = .5j*np.pi*ka*j1(ka)*hankel1(0,k*d)
            g[SIDE-1,SIDE-1] = .5j*np.pi*ka*hankel1(1,ka)-1
            kernel = np.zeros((2*SIDE,2*SIDE),dtype=complex)
            kernel[np.ix_(off%(2*SIDE),off%(2*SIDE))] = g
            for fold in FOLDS:
                identifier = f"{specimen}__fold{fold}"
                masks = folds_mask(y, angles, fold)
                mask = masks["train_mask"]
                cols, rows = mask.any(axis=0), mask.any(axis=1)
                area = np.ix_(rows,cols)
                # Masked zeros only meet the inherited CIE dense storage API.
                # The VE product below reads only the verified all-true submatrix.
                Y = np.where(mask[area], y[area], 0.)
                rect_rx, rect_tx = rectangle(mask[area])
                assert mask[area][np.ix_(rect_rx,rect_tx)].all()
                online = dict(B=B[:,cols], S=response["S"][rows], Y=Y, mask=mask[area],
                              kernel0=kernel, shape=np.array((SIDE,SIDE)), lower=0., upper=20.,
                              loss=0., delta=.15*np.linalg.norm(Y), centers=centers,
                              rx_id=np.flatnonzero(rows), tx_deg=angles[cols],
                              rect_rx=rect_rx, rect_tx=rect_tx)
                offline = dict(B=B, S=response["S"], Y=y, source_degrees=angles, **masks)
                np.savez_compressed(HERE / "online" / f"{identifier}__{f}.npz", **online)
                np.savez_compressed(HERE / "offline" / f"{identifier}__{f}.npz", **offline)
                records.append(dict(id=identifier, frequency=f, specimen=specimen, fold=fold,
                                    training=int(mask.sum()),
                                    folds={key:int(masks[key].sum()) for key in FOLD_KEYS},
                                    rectangle_rows=np.flatnonzero(rows)[rect_rx].tolist(),
                                    rectangle_tx_degrees=angles[cols][rect_tx].tolist(),
                                    median_empty_field_fit=float(np.median([x["validation_relative"] for x in cal]))))
    save_json(HERE / "input_receipt.json", records)


class ExactMonitor(Monitor):
    def audit(self, material, step, name):
        self.last_raw = material.copy()
        values, residuals = [], []
        for port in self.ports:
            self.timer.check()
            j, _, _, error = port.forward(material)
            self.timer.counts["exact_native_audit_calls"] += 1
            values.append(norm2(port.receive(j)-port.Y)/port.scale)
            residuals.append(error)
        return self.save(material, step, name, values, residuals)


def dbim(solve_ports, monitor, material, upper, *, steps, name, bounds_floor=None):
    """Original VIE tangent and damped box-constrained TV Gauss-Newton."""
    timer = monitor.timer
    shape, scale = solve_ports[0].shape, monitor.ports[0].upper.max()
    lower = np.zeros_like(upper) if bounds_floor is None else bounds_floor
    for step in range(1, steps+1):
        terms, damping_terms = [], []
        for port in solve_ports:
            timer.check()
            current, field, effective, error = port.forward(material, tangent=True)
            timer.counts[f"{name}_linearize"] += 1
            if error > SETTINGS.solve_rtol:
                raise ArithmeticError(f"Original VIE residual {error:g}")
            residual = port.receive(current)-port.Y
            damping_terms.append(float(np.mean(np.sum((abs(effective)**2).T @ port.mask * abs(field)**2,
                                                      axis=1))/port.scale))
            terms.append((port, residual, field, effective, effective.conj().T))
        damping = .02*max(np.mean(damping_terms), 1e-20)

        def objective(delta):
            timer.check()
            value, gradient = tv(material+delta, shape, scale)
            value *= TV_WEIGHT
            gradient *= TV_WEIGHT
            for port, residual, field, deriv, deriv_h in terms:
                resid = residual + np.where(port.mask, deriv @ (field*delta[:,None]), 0.)
                weight = len(terms)*port.scale
                value += .5*norm2(resid)/weight
                gradient += np.sum((field.conj()*(deriv_h @ resid)).real,axis=1)/weight
            return value+.5*damping*norm2(delta), gradient+damping*delta

        result = minimize(objective, np.zeros_like(material), jac=True, method="L-BFGS-B",
                          bounds=list(zip(lower-material,upper-material,strict=True)),
                          options=dict(maxiter=14,maxfun=42,ftol=1e-12,gtol=1e-10))
        base = objective(np.zeros_like(material))[0]
        for alpha in (1.,.5,.25,.125,.0625,.03125):
            timer.check()
            candidate = np.clip(material+alpha*result.x,lower,upper)
            monitor.last_raw = candidate.copy()
            if solve_ports is monitor.ports:
                if not monitor.audit(candidate,step,name):
                    continue
                fit = monitor.paid[-1][2]
            else:
                scores, errors = [], []
                for port in solve_ports:
                    timer.check()
                    j,_,_,e = port.forward(candidate)
                    timer.counts["virtual_line_search_calls"] += 1
                    scores.append(norm2(port.receive(j)-port.Y)/port.scale)
                    errors.append(e)
                if max(errors) > SETTINGS.solve_rtol:
                    continue
                fit = np.mean(scores)
            penalty = TV_WEIGHT*tv(candidate,shape,scale)[0]
            if .5*fit+penalty < base-1e-12:
                if solve_ports is not monitor.ports and not monitor.audit(candidate,step,name):
                    continue
                material = candidate
                timer.counts[f"{name}_accepted_updates"] += 1
                break
        else:
            return material, f"{name}_no_descent"
    return material, f"{name}_step_cap"


def partition(material):
    smooth = gaussian_filter(material.reshape(SIDE,SIDE),.75,mode="nearest")
    threshold = max(.08,.55*float(np.percentile(smooth,98)))
    groups,_ = label(smooth >= threshold, structure=np.ones((3,3),dtype=int))
    sizes = np.bincount(groups.ravel())
    sizes[0] = 0
    keep = (sizes[groups] >= 5).ravel()
    if not .008 <= np.mean(keep) <= .45:
        raise ArithmeticError(f"Invalid blind host support fraction {np.mean(keep):.4f}")
    return keep,threshold


def virtual_ports(ports,host,host_mask,timer):
    mixed, details = [], []
    for port in ports:
        timer.check()
        rows, cols = port.arrays["rect_rx"], port.arrays["rect_tx"]
        valid = port.mask[np.ix_(rows,cols)]
        if not valid.all():
            raise ValueError("Virtual combination tried to read unobserved train data")
        _, total, _, error = port.forward(host,incident=port.B[:,cols])
        timer.counts["virtual_design_state_calls"] += 1
        if error > SETTINGS.solve_rtol:
            raise ArithmeticError("Virtual design state residual beyond tolerance")
        u_h,u_r = total[host_mask],total[~host_mask]
        H = u_h.conj().T @ u_h / len(u_h)
        R = u_r.conj().T @ u_r / len(u_r)
        mu = .01*H.trace().real/len(cols)
        eig,vectors = eigh(R,H+mu*np.eye(len(cols)))
        a = vectors[:,-1:]
        a /= np.linalg.norm(a)
        receiver_incident, measured = port.B[:,cols] @ a, port.Y[np.ix_(rows,cols)] @ a
        arrays = dict(port.arrays, B=receiver_incident,S=port.S[rows],Y=measured,
                      mask=np.ones_like(measured,dtype=bool))
        mixed.append(Ports(arrays))
        details.append(dict(rank=1, source_degrees=port.arrays["tx_deg"][cols].tolist(),
                            n_receiver=len(rows), eigenvalues=eig.tolist(), ridge=float(mu),
                            A_real=a.real.ravel().tolist(), A_imag=a.imag.ravel().tolist()))
    return mixed,details


def solve_case(job):
    identifier,arm,budget = job
    started,cpu = perf_counter(),process_time()
    timer = _Timer(budget,started)
    with threadpool_limits(limits=1):
        ports = [Ports(load(HERE/"online"/f"{identifier}__{f}.npz")) for f in BANDS]
        monitor = ExactMonitor(ports,timer)
        air,host = np.zeros(SIDE**2),None
        details,error = {},None
        try:
            monitor.audit(air,0,"air")
            if arm == "soft_cie":
                stop = inherited_cie(ports,timer,monitor,"soft_cie")
            elif arm == "dbim_tv":
                _,stop = dbim(ports,monitor,air,ports[0].upper,steps=32,name=arm)
            else:
                stage1,_ = dbim(ports,monitor,air,ports[0].upper,steps=STAGE1_STEPS,name="stage1")
                host_mask,threshold = partition(stage1)
                host = np.where(host_mask,stage1,0.)
                upper = np.where(host_mask,host,ports[0].upper)
                details.update(host_fraction=float(np.mean(host_mask)),host_threshold=threshold)
                monitor.audit(host,0,"fitted_background")
                fit_ports = ports
                if arm == "ve":
                    fit_ports,details["design"] = virtual_ports(ports,host,host_mask,timer)
                _,stop = dbim(fit_ports,monitor,host,upper,steps=32,name=arm,bounds_floor=host)
        except _WallLimit:
            stop = "wall_budget"
        except (_PhysicalFailure,ArithmeticError,np.linalg.LinAlgError) as exc:
            stop,error = "numerical_stop",str(exc)
        elapsed,used_cpu = timer.wall(),process_time()-cpu
    paid = monitor.paid
    selected = min(paid,key=lambda x:x[2]) if paid else None
    out = HERE/"predictions"/identifier
    out.mkdir(exist_ok=True,parents=True)
    record = dict(id=identifier,arm=arm,budget_s=budget,wall_s=elapsed,cpu_s=used_cpu,
                  stop=stop,numerical_error=error,paid_count=len(paid),
                  counts=dict(timer.counts),trace=timer.history,**details)
    if selected is not None:
        wall,step,fit,material = selected
        record.update(selected_wall_s=wall,selected_step=step,selected_original_train_sse=fit)
        np.savez_compressed(out/f"{arm}.npz",selected=material,raw=monitor.last_raw,
                            host=np.array([]) if host is None else host,
                            paid_m=np.asarray([x[3] for x in paid]),paid_fit=np.asarray([x[2] for x in paid]))
    save_json(out/f"{arm}.json",record)
    return identifier,arm,stop,len(paid),round(elapsed,2),error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--budget",type=float,default=DEFAULT_BUDGET)
    parser.add_argument("--prepare",action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare_observations()
    jobs = [(ident,arm,args.budget) for _,_,ident in registry() for arm in ARMS]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(solve_case,jobs):
            print(*result,flush=True)


if __name__ == "__main__":
    main()
