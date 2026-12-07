"""Blind TE solve. Opens the legal packets only and seals completed predictions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, minimize
from threadpoolctl import threadpool_limits

from te_setup import (BASE_GROUP, IDS, INVERSE, LEGAL, N, SIGMA, coordinates,
                      group_from_packet, pixel_coeff, wave_solver, receivers)
from te_front import Exterior, Geometry, LOWER, UPPER, SIZE, local_exterior_receiver

ARMS = ("old_repeat", "fitted_repeat", "old_oed", "fitted_oed", "dbim_tv_oed", "dbim_tv_base")


def stacked(z):
    z = np.asarray(z).ravel()
    return np.r_[z.real, z.imag]


def e_shape(z):
    return float(np.sqrt(np.mean(abs(z/SIGMA)**2)))


def selector(legal, mode):
    group = group_from_packet(legal, "base")
    if mode == "repeat":
        receive = .5*(legal["base_data"]+legal["repeat_data"])
        return [(group, receive, np.sqrt(2.))]
    if mode == "base":
        return [(group, legal["base_data"], 1.)]
    return [(group_from_packet(legal, key), legal[key+"_data"], 1.) for key in ("base", "oed")]


def smooth_tv(x):
    eps = .045
    image = x.reshape(N, N)
    result = np.zeros_like(image)
    value = 0.
    for axis in (0, 1):
        jump = np.diff(image, axis=axis)
        root = np.sqrt(jump*jump + eps**2)
        slope = jump/root
        value += np.sum(root-eps)
        if axis == 0:
            result[:-1] -= slope
            result[1:] += slope
        else:
            result[:, :-1] -= slope
            result[:, 1:] += slope
    return float(value), result.ravel()


def pixel_invert(legal, mode, start, cycles):
    begin = perf_counter()
    batch = selector(legal, mode)
    solvers = []
    for group, obs, weight in batch:
        wave = wave_solver(group)
        wave.receiver = local_exterior_receiver(wave, *receivers(group[2]))
        solvers.append((wave, obs, weight))
    total = sum(obs.size for _, obs, _ in solvers)
    den = SIGMA*np.sqrt(total)
    lam = .0011
    merit = np.inf
    history = []
    counts = dict(factorizations=0, primal_rhs=0, transpose_rhs=0, state_residual=0.)

    def evaluate(x):
        out = []
        for wave, target, weight in solvers:
            data = wave.solve(pixel_coeff(x))
            counts["primal_rhs"] += data.y.shape[1]
            counts["factorizations"] += 1
            counts["state_residual"] = max(counts["state_residual"], data.residual)
            out.append((data, weight))
        d = np.concatenate([stacked(weight*(state.y-obs)/den)
                            for (state, weight), (_, obs, _) in zip(out, solvers, strict=True)])
        return out, d, .5*(d@d) + lam*smooth_tv(x)[0]

    x = start.copy()
    xstate, e, merit = evaluate(x)
    stop = "paid iteration limit"
    for index in range(cycles):
        matrix = []
        for (state, weight), (wave, _, _) in zip(xstate, solvers, strict=True):
            Jt = wave.jacobian(state).reshape(-1, N*N, 3)
            raw = -(Jt[:, :, 0]+Jt[:, :, 1]) / (1.+x)**2
            matrix.extend([raw.real*weight/den, raw.imag*weight/den])
            counts["transpose_rhs"] += state.y.shape[0]
        a = np.vstack(matrix)

        def model(trial):
            dx = trial-x
            d = e+a@dx
            reg, gra = smooth_tv(trial)
            cost = .5*(d@d) + lam*reg + .004*(dx@dx)/N
            tangent = a.T@d + lam*gra + (.008/N)*dx
            return cost, tangent

        propose = minimize(model, x, jac=True, method="L-BFGS-B",
                           bounds=[(0., 7.)]*x.size,
                           options={"maxiter": 70, "ftol": 1e-9, "gtol": 2e-6}).x
        for damping in (1., .5, .25, .125, .0625):
            trial = x+damping*(propose-x)
            trial_state, trial_r, scored = evaluate(trial)
            if scored < merit - 1e-9:
                break
        else:
            stop = "line search rejected"
            break
        history.append(dict(iteration=index+1, fit_sigma=float(np.linalg.norm(trial_r)), merit=float(scored),
                            time=perf_counter()-begin, factorizations=counts["factorizations"]))
        delta = (merit-scored)/max(merit,1e-30)
        x, xstate, e, merit = trial, trial_state, trial_r, scored
        if delta < 1e-5:
            stop = "small actual reduction"
            break
    maps = [state.y for state, _ in xstate]
    return x, maps, dict(wall_s=perf_counter()-begin, fit_sigma=float(np.linalg.norm(e)), merit=float(merit),
                         stop=stop, counts=counts, history=history)


def rectangle(xy, weights):
    weights = np.maximum(weights, 0)
    s = max(1e-20, weights.sum())
    mean = weights @ xy / s
    delta = xy-mean
    eig, axis = np.linalg.eigh((delta.T*weights) @ delta / s)
    along = axis[:, -1]
    angle = (np.arctan2(*along[::-1])+np.pi/2)%np.pi-np.pi/2
    lengths = np.sqrt(3*eig.clip(0))[::-1]
    amp = np.clip(np.quantile(weights[weights>0], .78) * 2.0, 1.6, 4.8) if np.any(weights>0) else 2.4
    return np.r_[mean, lengths, angle, amp]


def seed_geometry(pixel, legal):
    setup = perf_counter()
    x = coordinates().reshape(-1,2)
    threshold = max(.11, .16*pixel.max())
    weight = np.maximum(pixel-threshold,0.)**1.15
    if not weight.any():
        weight = np.exp(-np.sum(x*x,axis=1)/.18**2)
    whole = rectangle(x,weight)
    c, s = np.cos(whole[4]), np.sin(whole[4])
    axes = np.array([[c,s],[-s,c]])
    relative = (x-whole[:2]) @ axes.T
    candidates = [np.r_[whole, whole[:2] + [.059,.094], [.105,.048,whole[4]-.173,.32]]]
    for dim in (0,1):
        choice = relative[:,dim]>0.
        candidates.append(np.r_[rectangle(x,weight*choice),rectangle(x,weight*(~choice))])
    solver = Exterior(BASE_GROUP)
    truth_free = legal["base_data"]
    evaluated = []
    for p in candidates:
        p = np.clip(p,LOWER+.0001,UPPER-.0001)
        estimate, _ = solver.assemble(Geometry(p,False),p,False,False)
        evaluated.append((e_shape(estimate-truth_free),p))
    f, p = min(evaluated,key=lambda y:y[0])
    return p, dict(seed_train_sigma=f,seed_candidates=[float(d[0]) for d in evaluated],
                   seed_wall_s=perf_counter()-setup, counts=solver.counter)


def geometry_invert(legal, mode, p0, fixed, max_steps):
    begin = perf_counter()
    batch = selector(legal, mode)
    measured = [(Exterior(group), obs, weight) for group, obs, weight in batch]
    total = sum(obs.size for _, obs, _ in measured)
    den = SIGMA*np.sqrt(total)
    history, errors = [], []
    memory = {}
    best = {"loss": np.inf}

    def physical(p):
        if "p" in memory and np.array_equal(p,memory["p"]):
            return memory["r"],memory["j"]
        try:
            geom = Geometry(p,True)
            residual, jacobian, outputs = [], [], []
            for op, obs, weight in measured:
                y, j = op.assemble(geom,p,fixed,True)
                if not np.isfinite(y).all() or op.counter["max_state_residual"] > 2e-3:
                    raise ArithmeticError("unstable field")
                residual.append(stacked((y-obs)*weight/den))
                raw = j.reshape(-1,SIZE)*weight/den
                jacobian.extend([raw.real,raw.imag])
                outputs.append(y)
            r,j=np.concatenate(residual),np.vstack(jacobian)
            f=float(r@r)
            history.append({"fit_sigma":f**.5,"wall_s":perf_counter()-begin,
                            "factorizations":sum(op.counter["factorizations"] for op,_,_ in measured)})
            if f < best["loss"]:
                best.update(p=p.copy(), loss=f, wave=outputs, j=j.copy())
        except (ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:
            errors.append(str(e))
            r,j=np.full(2*total,1e3),np.zeros((2*total,SIZE))
        memory.update(p=p.copy(),r=r,j=j)
        return r,j

    answer = least_squares(lambda p: physical(p)[0],p0,jac=lambda p: physical(p)[1],
                           bounds=(LOWER,UPPER),x_scale=np.tile([.23,.23,.23,.16,.42,3.],2),
                           ftol=2e-6,gtol=2e-6,xtol=2e-6,max_nfev=max_steps)
    if "wave" not in best:
        raise ArithmeticError("No legal finite candidate for "+str(fixed)+":"+mode)
    spectral = np.linalg.svd(best["j"],compute_uv=False)
    return best["p"],best["wave"],dict(wall_s=perf_counter()-begin,fit_sigma=best["loss"]**.5,
                                        stop=answer.message, exact_tangent_trial_rejections=errors,
                                        history=history, best_singular=spectral.tolist(),
                                        counts=[op.counter for op,_,_ in measured])


def save_endpoint(folder, arm, params, waves, receipt):
    item = {f"wave_{i}": wave for i,wave in enumerate(waves)}
    np.savez_compressed(folder/(arm+".partial.npz"), parameters=params, **item)
    (folder/(arm+".partial.npz")).replace(folder/(arm+".npz"))
    (folder/(arm+".json")).write_text(json.dumps(receipt,ensure_ascii=False,indent=2))


def complete_object(job):
    name, budget, tv_iter = job
    folder=INVERSE/name
    folder.mkdir(exist_ok=True)
    with np.load(LEGAL/(name+".npz"),allow_pickle=False) as packet:
        legal={key:packet[key] for key in packet.files}
    with threadpool_limits(limits=1):
        seed_path=folder/"initial.npz"
        if not seed_path.exists():
            x,_,warm=pixel_invert(legal,"base",np.full(N*N,.001),4)
            p,common=seed_geometry(x,legal)
            np.savez_compressed(seed_path,pixel=x,parameters=p)
            (folder/"initial.json").write_text(json.dumps({"pixel":warm,"shape":common},ensure_ascii=False,indent=2))
        else:
            init=np.load(seed_path,allow_pickle=False)
            x,p=init["pixel"],init["parameters"]
        for name_arm in ARMS:
            if (folder/(name_arm+".json")).exists():
                continue
            if name_arm.startswith("dbim"):
                mode=name_arm.split("_")[-1]
                params,waves,entry=pixel_invert(legal,mode,x,tv_iter)
            else:
                shape,mode=name_arm.split("_")
                params,waves,entry=geometry_invert(legal,mode,p,shape=="fitted",budget)
            save_endpoint(folder,name_arm,params,waves,entry)
            print(name,name_arm,"fit",f"{entry['fit_sigma']:.3f}",
                  "wall",f"{entry['wall_s']:.2f}",entry["stop"],flush=True)
    receipts={arm:json.loads((folder/(arm+".json")).read_text())["fit_sigma"] for arm in ARMS}
    (folder/"COMPLETE.json").write_text(json.dumps({"arms":receipts}))
    return name


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--max-nfev",type=int,default=27)
    ap.add_argument("--tv-iterations",type=int,default=13)
    args=ap.parse_args()
    INVERSE.mkdir(exist_ok=True)
    pending=[(name,args.max_nfev,args.tv_iterations) for name in IDS if not (INVERSE/name/"COMPLETE.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(complete_object,pending):
            print(name,"six arms physically sealed",flush=True)
    (INVERSE/"ALL_PREDICTIONS_SEALED.json").write_text(json.dumps({"ids":IDS,"arms":ARMS}))


if __name__=="__main__":
    main()
