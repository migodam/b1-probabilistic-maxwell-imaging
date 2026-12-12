"""Frozen phantom generator for P8-v2. Inversion must never import this module."""
import argparse
import json
import os
from time import perf_counter, process_time
import gc
import traceback

for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from b_model import (BASE, CASES, FREQ, RUN, HERE, Fixture, debye, cole_cole, contract, ensure_design)
from acquire import thermal, parent_grid

B = (BASE, 0., 0.)
A = (1., 0., 0.)
F = (3.116, 1.592, 0.050)
L = (12.99, 24.40, 0.397)
M = (13.81, 35.55, 0.738)
H = (23.20, 46.05, 1.306)


def phantom(points, name):
    def ell(center, axes, power=2):
        return np.sum(((points - center) / axes)**power, axis=1) < 1

    result = np.tile(B, (len(points), 1))
    if name == "d1":
        mask = ell((-.014,.016,-.009), (.345,.295,.315))
        roi = mask & ell((.085,-.043,.035), (.152,.135,.143))
        result[mask], result[roi] = L, H
    elif name == "d2":
        mask = ell((.018,-.016,.015), (.299,.334,.267), 4)
        roi = mask & ell((-.039,.033,-.012), (.157,.171,.132))
        result[mask], result[roi] = M, A
    elif name == "d3":
        left = ell((-.194,-.061,.029), (.154,.195,.207))
        roi = ell((.161,.065,-.042), (.174,.167,.132))
        mask = left | roi
        result[left], result[roi] = F, M
    elif name == "d4":
        center, axes = (-.016,.01,.021), np.array([.326,.277,.247])
        mask = ell(center, axes, 4)
        roi = ell(center, .55 * axes, 4)
        result[mask] = F
    else:
        raise ValueError(name)
    return np.column_stack((result, mask, roi))


# eps_inf, step, tau (ps), alpha, conductivity (S/m). First row is the bath.
LAZ = np.array([[BASE, 0., 0., 0., 0.],
                [7.821, 41.48, 10.66, .047, .713],
                [5.573, 34.57, 9.149, .095, .524],
                [3.140, 1.708, 14.65, .061, .036],
                [6.749, 50.09, 10.50, .051, .794]])
SEED = 8212120
KINDS = ("fine", "constant", "coarse", "galerkin")


def new_geometry(points, name):
    x, y, z = points.T
    label = np.zeros(len(points), dtype=np.int8)
    def region(center, axes, power=2):
        return np.sum(abs((q-center)/axes)**power, axis=1) < 1
    if name == "u1":
        q = np.column_stack((x+.042*np.sin(10*y),y-.16*z,z+.026*np.sin(12*x)))
        body = region((.012,-.018,.016),(.367,.299,.315))
        gland = region((-.043,.018,-.006),(.268,.199,.251),3)
        roi = body & region((.075,-.054,.05),(.147,.119,.135))
        label[body], label[body & gland], label[roi] = 3, 1, 4
    elif name == "u2":
        q = np.column_stack((x-.12*y,y+.033*np.cos(11*z),z+.055*np.sin(10*x)))
        body = (region((-.096,.035,.015),(.274,.29,.206)) |
                region((.147,-.067,-.045),(.21,.22,.259),3))
        fat = region((-.131,.091,-.045),(.148,.15,.118))
        roi = body & region((.151,-.04,.04),(.145,.114,.139))
        label[body], label[body & fat], label[roi] = 2, 3, 1
    elif name == "u3":
        q = np.column_stack((x+.03*np.sin(14*z),y+.21*x,z-.041*np.cos(12*y)))
        body = (region((.007,-.012,-.006),(.31,.346,.269),3) &
                ~region((-.246,-.163,.104),(.13,.175,.196)))
        fat = (region((.169,.16,-.044),(.159,.209,.24)) |
               region((-.111,.131,.125),(.098,.15,.174)))
        roi = body & region((-.091,-.077,-.079),(.158,.14,.135),3)
        label[body], label[body & fat], label[roi] = 1, 3, 4
    elif name == "u4":
        q = np.column_stack((x-.025*np.cos(14*y),y+.025*np.sin(11*x),z+.14*y))
        body = (region((-.023,-.035,.018),(.332,.289,.227)) |
                region((.118,.11,.005),(.204,.206,.185)))
        roi = body & region((.089,-.064,.052),(.054,.044,.047))
        label[body], label[roi] = 3, 2
    else:
        raise ValueError(name)
    return label, roi


def down(field):
    return np.stack([parent_grid(x) for x in field])


def volume(case, n, frequencies):
    """No grid intermediates enter another acquisition, except 2x2x2 restriction."""
    h = 1.25/n
    axis = (np.arange(n)+.5-n/2)*h
    points = np.stack(np.meshgrid(axis,axis,axis,indexing="ij"),-1).reshape(-1,3)
    order = 4
    shifts = (np.arange(order)+.5)/order-.5
    old = case.startswith("d")
    channels = 5 if old else len(LAZ)+1
    total = np.zeros((n**3,channels))
    for k in np.ndindex((order,)*3):
        coord = points + h*shifts[list(k)]
        if old:
            total += phantom(coord, case)
        else:
            label, roi = new_geometry(coord, case)
            total[np.arange(len(label)),label] += 1.
            total[:,-1] += roi
    data = (total.T/order**3).reshape((channels,n,n,n))
    result = {}
    if old:
        theta = data[:3]
        occupancy = data[3]
        eps = np.stack([debye(theta,f) for f in frequencies])
    else:
        table = LAZ.copy()
        if case in ("u1","u2"):
            table[:,3] = 0
        weights = data[:-1]
        assert (weights.sum(axis=0)==1).all()
        theta = (table[:,[0,1,4]].T @ weights.reshape(len(table),-1)).reshape(3,n,n,n)
        occupancy = 1 - weights[0]
        coeff = np.stack([cole_cole(table[:,[0,1,4]].T,f,table[:,2]*1e-12,table[:,3])
                          for f in frequencies])
        eps = (coeff @ weights.reshape(len(table),-1)).reshape(len(frequencies),n,n,n)
        result.update(constituents=table, weights32=weights, weights16=down(weights))
    masks = np.stack([occupancy,data[-1]])
    for m, p, r, pair in ((n,theta,eps,masks),(n//2,down(theta),down(eps),down(masks))):
        assert (r.real>=1-1e-12).all() and (r.imag>=-1e-12).all()
        result.update({f"theta{m}":p, f"eps{m}":r, f"fraction{m}":pair[0],
                       f"roi_fraction{m}":pair[1], f"mask{m}":pair[0]>=.5,
                       f"roi{m}":pair[1]>=.5})
    assert result[f"roi{n}"].sum() > 0
    return result


def setup_tolerance(case):
    rng = np.random.default_rng(SEED+CASES.index(case))
    return rng, rng.uniform(.995,1.005,(12,3,3))


def nominal_data(case,codes,frequencies):
    _, tol = setup_tolerance(case)
    return np.array([contract.load_states(codes, f, tol) for f in frequencies])


def solve_one(op,eps,gamma):
    before = op.ledger.copy()
    s,_,_,res = op.evaluate(eps/BASE-1)
    st = s[:16,:16]
    w = contract.coded(st,gamma)
    audit = dict(**op.last_audit, ledger=dict(op.ledger-before),
                 max_gamma=float(abs(gamma).max()),max_coded_norm=float(np.linalg.svd(w,compute_uv=False).max()),
                 mps_peak_live_bytes=int(op.ledger["mps_peak_live_bytes_sampled"]),
                 mps_driver_bytes=int(op.ledger["mps_driver_bytes_sampled"]))
    if (not np.isfinite(s).all() or res>3e-6 or audit["main_spectral_norm_s"]>1+1e-6 or
            audit["main_min_hermitian_z"]<-1e-6 or audit["max_gamma"]>=1 or
            audit["max_coded_norm"]>1+1e-6):
        raise ArithmeticError(audit)
    return s,audit


def sweep(data,frequencies,n,codes,check_path,device,kinds=KINDS):
    """Checkpoint each independently audited material solve and each setup."""
    gammas = {case:nominal_data(case,codes,frequencies) for case in data}
    start,cpu = perf_counter(),process_time()
    check_path.mkdir(exist_ok=True,parents=True)
    for i in reversed(range(len(frequencies))):
        f = frequencies[i]
        for m, fine, group in ((n,True,("fine","constant")),(n//2,False,("coarse",)),(n//2,True,("galerkin",))):
            op = None
            for case in data:
                for kind in group:
                    if kind not in kinds:
                        continue
                    base = check_path / f"{case}_{kind}_{i}.npz"
                    if base.exists():
                        continue
                    try:
                        if op is None:
                            t,c = perf_counter(),process_time()
                            op = Fixture(m,f,fine=fine,held=True,device=device)
                            event=dict(m=m,frequency=f,fine=fine,device=device,setup_wall_s=perf_counter()-t,
                                       setup_cpu_s=process_time()-c)
                            with (check_path/"setup.jsonl").open("a") as fp:
                                fp.write(json.dumps(event)+"\n")
                        t,c = perf_counter(),process_time()
                        volume_spectrum = data[case][f"eps{m}"]
                        eps = volume_spectrum[i] if kind!="constant" else volume_spectrum[:-1].mean(axis=0)
                        s, audit = solve_one(op,eps,gammas[case][i])
                        audit.update(case=case,n=m,frequency=f,kind=kind,device=device,
                                     wall_s=perf_counter()-t,cpu_s=process_time()-c)
                        contract.write_npz(base,s=s,blank=op.background_S,audit=json.dumps(audit))
                        print(f"{case} {kind} {f} GHz {audit['wall_s']:.3f}s {audit['max_original_residual']:.3g}",
                              flush=True)
                    except Exception:
                        with (check_path/"failures.log").open("a") as fp:
                            fp.write(f"{case} {kind} {f} GHz {device}\n")
                            traceback.print_exc(file=fp)
                        raise
            del op
            gc.collect()
            if device=="mps":
                import torch
                torch.mps.empty_cache()
    elapsed = dict(wall_s=perf_counter()-start,cpu_s=process_time()-cpu)
    with (check_path/"sweeps.jsonl").open("a") as fp:
        fp.write(json.dumps(elapsed)+"\n")
    return elapsed


def load_blocks(states,gammas):
    coded = np.stack([contract.coded(s[:16,:16],g) for s,g in zip(states,gammas,strict=True)])
    probe = np.stack([contract.held_probe_response(s,g) for s,g in zip(states,gammas,strict=True)])
    return dict(coded=coded[:-1], h1=probe[:-1], h2=coded[-1], h12=probe[-1])


def read_sweep(case,kinds,frequencies,check_path):
    outputs, audits = {}, []
    for kind in kinds:
        total,blank = [],[]
        for i, f in enumerate(frequencies):
            with np.load(check_path/f"{case}_{kind}_{i}.npz") as data:
                total.append(data["s"])
                blank.append(data["blank"])
                report = json.loads(str(data["audit"]))
                assert report["frequency"]==f and report["case"]==case and report["kind"]==kind
                audits.append(report)
        outputs[kind+"_s"] = np.stack(total)
        outputs["blank_s"] = np.stack(blank)
    return outputs,audits


def seal_case(case,volume,codes,check_path):
    gamma = nominal_data(case,codes,FREQ)
    rng, tol = setup_tolerance(case)
    states, audits = read_sweep(case,KINDS,FREQ,check_path)
    vault = dict(**volume,**states,tolerance=tol,real_gamma=gamma,frequency_ghz=np.array(FREQ))
    for kind in (*KINDS,"blank"):
        for block,value in load_blocks(states[kind+"_s"],gamma).items():
            key = block+"_clean" if kind=="fine" else block+"_blank" if kind=="blank" else kind+"_"+block
            vault[key] = value
    schedule = contract.acquisition_times(70)["coded"]
    sigma = schedule["thermal_sigma"]
    legal = {}
    for block in ("coded","h1","h2","h12"):
        clean = vault[block+"_clean"]
        dest = legal if block=="coded" else vault
        noise = thermal(rng,clean.shape,symmetric=block in ("coded","h2"))
        dest[block+"_70"] = clean+sigma*noise
        dest[block+"_sigma_70"] = sigma
    contract.write_npz(RUN/"vault"/f"{case}.npz",**vault)
    contract.write_json(RUN/"vault"/f"{case}_audit.json",dict(case=case,seed=SEED+CASES.index(case),
                        schedule=schedule,solver=audits,seconds=sum(r["wall_s"] for r in audits),
                        cpu_seconds=sum(r["cpu_s"] for r in audits)))
    contract.write_npz(RUN/"legal"/f"{case}.npz",**legal)


def generate(device):
    start,cpu = perf_counter(),process_time()
    codes = ensure_design()
    check_path = RUN/"checks"/"states"
    if all((RUN/"legal"/f"{c}.npz").exists() and (RUN/"vault"/f"{c}.npz").exists()
           for c in CASES) and (HERE/"evidence/b_check_acquire.json").exists():
        print("All legal and private observations exist")
        return
    data = {c:volume(c,32,FREQ) for c in CASES}
    contract.write_json(RUN/"checks"/"volumes.json",
                        {c:dict(object_vox=int(v["mask32"].sum()),roi_vox=int(v["roi32"].sum()))
                         for c,v in data.items()})
    timing = sweep(data,FREQ,32,codes,check_path,device)
    for c in CASES:
        seal_case(c,data[c],codes,check_path)
    setups = [json.loads(row) for row in (check_path/"setup.jsonl").read_text().splitlines()]
    totals = [json.loads(row) for row in (check_path/"sweeps.jsonl").read_text().splitlines()]
    contract.write_json(HERE/"evidence/b_check_acquire.json",
                        dict(setups=setups,sweeps=totals,wall_s=perf_counter()-start,cpu_s=process_time()-cpu,
                             latest_sweep=timing))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    generate(parser.parse_args().device)
