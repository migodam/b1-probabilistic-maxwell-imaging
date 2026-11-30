"""Independent synthetic materials, fully solved fine fields and portable inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import pi
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import hankel1, jv

from campaign_inputs import _kernel, _make_case


ROOT_ENTROPY = 202611308413
ROLES = {"development": 11, "repair_dev": 17, "pressure": 29, "train": 43, "validation": 47,
         "gain_development":53,"gain_confirmation":59}


def geometry_rng(role, index):
    return np.random.default_rng(np.random.SeedSequence([ROOT_ENTROPY, ROLES[role], index]))


def coords(side):
    axis = (np.arange(side) + .5) / side - .5
    y, x = np.meshgrid(axis, axis, indexing="ij")
    return np.c_[x.reshape(-1), y.reshape(-1)]


def make_material(role, index, side, *, samples=4):
    """One continuous parameter draw projected independently onto each cell grid."""
    rng = geometry_rng(role, index)
    family = index % 8
    shift = rng.uniform(-.075, .075, 2)
    angle = rng.uniform(-pi, pi)
    rx, ry = rng.uniform(.17, .29), rng.uniform(.12, .24)
    shift2 = rng.uniform(-.05, .05, 2)
    scale = rng.uniform(.5, 18.)
    if role == "pressure":
        scale = rng.uniform(7., 16.)
    if role == "development":
        scale = (13.0, 3.8, 4.2, 5.1)[index % 4]
    if role == "repair_dev":
        scale = (2.6,5.8,13.0)[index%3]
    p = coords(side)
    q = ((np.arange(samples) + .5) / samples - .5) / side
    result = np.zeros(len(p))
    c, s = np.cos(angle), np.sin(angle)
    pattern = []
    for dy in q:
        for dx in q:
            u, v = (p + np.array([dx,dy]) - shift).T
            x, y = c*u+s*v, -s*u+c*v
            radial = (x/rx)**2 + (y/ry)**2
            disk = radial < 1.0
            hole = (((x-shift2[0])/(.53*rx))**2 + ((y-shift2[1])/(.6*ry))**2 < 1.)
            block = (abs(x) < rx) & (abs(y) < ry)
            faceA = ((x+.46*rx)/(.63*rx))**2 + (y/(.76*ry))**2 < 1.
            faceB = ((x-.54*rx)/(.52*rx))**2 + ((y-.16*ry)/(.49*ry))**2 < 1.
            if family == 0:
                level = disk * (0.75 + 0.25*(x/rx)**2)
            elif family == 1:
                level = (disk & ~hole).astype(float)
            elif family == 2:
                level = (faceA | faceB | ((abs(y) < .12*ry) & (abs(x) < .60*rx))).astype(float)
            elif family == 3:
                level = (block & ~hole).astype(float)
            elif family == 4:
                level = (disk & ~hole).astype(float) + .52*hole*disk
            elif family == 5:
                level = np.maximum(faceA*.64,faceB*1.)
                level = np.maximum(level,.48*(((x/rx)**2 + ((y+.95*ry)/(.39*ry))**2) < 1.))
            elif family == 6:
                level = (disk & ~(hole | (((x-.54*rx)/(.21*rx))**2+((y+.28*ry)/(.24*ry))**2 < 1))).astype(float)
            else:
                taper = np.maximum(1-radial,0)
                level = taper*(.5+.5*np.cos(2*x/rx+.7*y/ry)**2)
            result += scale * level
            pattern.append(level > .12)
    result /= samples*samples
    if role == "repair_dev" and index<3:
        result+=.1
    support = np.sum(pattern, axis=0) >= .5*samples*samples
    source = dict(role=role, index=index, seed=[ROOT_ENTROPY, ROLES[role], index],
                  family=family, shift=shift.tolist(), angle=angle, axes=[rx,ry],
                  offsets=shift2.tolist(), contrast=scale)
    return result, support, source


def geometry_digest(mask):
    image = np.asarray(mask, dtype=bool)
    return hashlib.blake2b(np.asarray(image.shape, dtype="<i4").tobytes() +
                           np.packbits(image, bitorder="little").tobytes(), digest_size=20).hexdigest()


def make_acquisition(side, electrical, topology, noise_rng, *, tx=12, rx=24, rotate=0.0):
    """Unit-ROI equal-area disk TM with declared incident waves in both grids."""
    k = 2*pi*electrical
    radius = 1/(side*np.sqrt(pi))
    grid = coords(side)
    full = np.arange(tx)*2*pi/tx + rotate
    half_width = {"full":2*pi, "half":pi, "arc120":2*pi/3, "missing":2*pi,
                  "line_arc":pi, "opposite":pi, "same":pi}[topology]
    angles = np.linspace(-.5*half_width,.5*half_width,rx,endpoint=False) + rotate
    external = lambda d: .5j*np.pi*k*radius*jv(1, k*radius)*hankel1(0, k*d)
    if topology in ("line_arc","opposite","same"):
        along_t = np.linspace(-.9,.9,tx)
        along_r = np.linspace(-.9,.9,rx)
        sources = np.c_[np.full(tx,-1.7), along_t]
        if topology == "line_arc":
            receivers = 1.8*np.c_[np.cos(angles),np.sin(angles)]
        else:
            constant = 1.7 if topology == "opposite" else -1.7
            receivers = np.c_[np.full(rx,constant),along_r+.045]
        B = hankel1(0,k*np.linalg.norm(grid[:,None]-sources[None,:],axis=2))
    else:
        direction = np.c_[np.cos(full),np.sin(full)]
        B = np.exp(1j*k*(grid@direction.T))
        receivers = 1.8*np.c_[np.cos(angles),np.sin(angles)]
    S = external(np.linalg.norm(receivers[:,None]-grid[None,:],axis=2))
    mask = np.ones((rx,tx),dtype=bool)
    if topology == "missing":
        mask = noise_rng.random(mask.shape) > .19
        mask[rx//2] = True
    return B, S, mask, grid, radius, k


class FineUnqualified(RuntimeError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(f"Fine original Maxwell solve did not qualify: {receipt['solves']}")


def fine_prediction(material, public, device, *, return_current=False):
    import torch
    from gpu_solver import TorchGreen, TorchPhysicalAudit, TorchPorts
    B, S, mask, grid, radius, k = public
    side = int(round(len(grid)**.5))
    begin, cpu = perf_counter(), process_time()
    counts = Counter()
    dtype = torch.complex128
    kernel = _kernel(grid, (side,side), radius, k)
    green = TorchGreen(kernel, (side,side), counts, device=device, dtype=dtype)
    fake_y = np.zeros(mask.shape, dtype=np.complex128)
    ports = TorchPorts(S, fake_y, mask, counts, device=device, dtype=dtype)
    if side >= 96:
        from fine_solve import refined_support_solve
        from krylov_pressure import solve_supported
        solved=refined_support_solve(material,B,green,rtol=1e-8)
        if solved is None or not solved.converged:
            initial=None if solved is None else solved.current
            solved = solve_supported(material,B,green,rtol=1e-8,initial=initial,bicgstab_maxiter=320,
                                     gmres_restart=80,gmres_restarts=10,check_every=8)
    else:
        audit = TorchPhysicalAudit(green, ports, B, counts, rtol=1e-8,
                                   restart=80, max_restarts=8, check_every=10,
                                   recovery_restarts=5, lu_fallback_max=2500)
        solved = audit.solve(material)
    report = dict(alpha=0., qualified=solved.converged, method=solved.method,
                  iterations=solved.iterations, max_original_state_relres=float(solved.max_relative_residual))
    if solved.converged:
        pred = (solved.current if return_current else ports.apply(solved.current)).detach().cpu().numpy()
    receipt = dict(solves=[report], cpu_s=process_time()-cpu, wall_s=perf_counter()-begin,
                   counts=dict(counts))
    if not solved.converged:
        raise FineUnqualified(receipt)
    return pred, receipt


def _atomic_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def _atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def load_generated(directory, key):
    path = Path(directory) / "online" / (key+".npz")
    with np.load(path, allow_pickle=False) as raw:
        if set(raw.files) != {"B", "S", "Y", "mask", "centers", "radius", "k0", "metadata"}:
            raise ValueError(f"Unexpected online arrays in {path}")
        B,S,Y,mask,grid = (raw[k] for k in ("B","S","Y","mask","centers"))
        radius,k = raw["radius"].item(),raw["k0"].item()
        meta = json.loads(raw["metadata"].item())
    host=meta.get("host",0.)
    return _make_case(
        key, meta["object_id"], meta["role"], meta["role"], B, S, Y, grid,
        (meta["coarse"],)*2, radius, k, mask=mask, delta=meta["delta"], metadata=meta,
        lower=.02 if host else 0.,initial=np.full(len(grid),host),
    )


def declared_conditions(role, index):
    if role == "development":
        return [(e,t,n,tx,rx,48,(coarse,)) for e,t,n,tx,rx,coarse in
                [(.96,"half",.02,12,24,24), (2.68,"full",.10,20,40,32),
                 (4.0,"full",.10,20,40,32), (5.35,"half",.10,6,32,32)][index:index+1]]
    if role == "pressure":
        return [(e,t,.10,12,24,256,(64,128)) for e in (6.0,8.0) for t in ("full","half")]
    if role == "repair_dev":
        group=index//3
        topology=("full","half","missing")[index%3]
        e=(.96,2.67,4.0,5.33)[group]
        tx=(12,12,6,8)[group]
        return [(e,topology,.02 if group==0 else .10,tx,24,48,(24 if group==0 else 32,))]
    if role in ("gain_development","gain_confirmation"):
        cells=((1.15,"half",.10,8),(1.60,"missing",.20,8),(2.35,"arc120",.10,9),
               (2.90,"opposite",.20,10),(3.60,"line_arc",.10,10),(4.10,"same",.20,10),
               (4.75,"half",.10,12),(5.35,"full",.20,12))
        electrical,topology,noise,tx=cells[index]
        return [(electrical,topology,noise,tx,24,96,(32,))]
    rng = geometry_rng(role,index+1_000_000)
    e = rng.uniform(1.,5.5)
    names = ("full","half","arc120","missing","full","half")
    top = names[index % len(names)]
    n = rng.uniform(.02,.25)
    tx = int(rng.integers(6,13))
    return [(e,top,n,tx,24,96,(32,))]


def generate(directory, role, count, device, gate=None, *, offset=0,manifest_name="manifest.json"):
    directory = Path(directory)
    if Path(manifest_name).name!=manifest_name or not manifest_name.endswith(".json"):
        raise ValueError("Specify a JSON file name for the generation receipt")
    if role in ("train","validation"):
        if not gate or not json.loads(gate.read_text(encoding="utf-8")).get("authorizes_network_training"):
            raise ValueError("The frozen pure-physics gate must pass before training data generation")
    roster = {"role":role, "ids":[], "materials":{}}
    errors = []
    for index in range(offset, offset+count):
        oid = f"tap_{role}_{index:04d}"
        material32, support32, provenance = make_material(role,index,32)
        roster["materials"][oid] = dict(
            provenance=provenance, support32_blake2b=geometry_digest(support32.reshape(32,32)),
            material_support32_blake2b=geometry_digest((material32>.5).reshape(32,32)))
        shared_fine = {}
        for number, (electrical, top, noise, tx, rx, fine, coarse) in enumerate(declared_conditions(role,index)):
            keys = [f"{oid}__{number:02d}_{side}" for side in coarse]
            if all((directory/"online"/(key+".npz")).exists() and
                   (directory/"truth"/(key+".npz")).exists() and
                   (directory/"forward"/(key+".json")).exists() for key in keys):
                roster["ids"] += keys
                continue
            seed = [ROOT_ENTROPY,ROLES[role],index,number,32]
            noise_rng = np.random.default_rng(np.random.SeedSequence(seed))
            excitation_rng = np.random.default_rng(np.random.SeedSequence(
                [ROOT_ENTROPY,ROLES[role],index,number//2,91])) if role == "pressure" else noise_rng
            rotate = excitation_rng.uniform(-pi/3,pi/3)
            w = noise_rng.standard_normal((rx,tx))+1j*noise_rng.standard_normal((rx,tx))
            mf, _, _ = make_material(role,index,fine)
            fine_public = make_acquisition(fine,electrical,top,noise_rng,tx=tx,rx=rx,rotate=rotate)
            try:
                if role == "pressure":
                    if electrical not in shared_fine:
                        state, solve_receipt = fine_prediction(mf,fine_public,device,return_current=True)
                        shared_fine[electrical] = state, solve_receipt, keys[0]
                    state, solve_receipt, owner = shared_fine[electrical]
                    start,cpu = perf_counter(),process_time()
                    clean = np.where(fine_public[2],fine_public[1]@state,0.)
                    solve_receipt = dict(solve_receipt, shared_state_owner=owner,
                                         projection_wall_s=perf_counter()-start,
                                         projection_cpu_s=process_time()-cpu)
                else:
                    clean, solve_receipt = fine_prediction(mf,fine_public,device)
            except RuntimeError as error:
                failed = dict(keys=keys,error=str(error),paid=getattr(error,"receipt",None))
                errors.append(failed)
                _atomic_json(directory/"failed_forward"/(keys[0]+".json"),failed)
                print(f"UNQUALIFIED {keys[0]} {error}",flush=True)
                continue
            mask_state = noise_rng.bit_generator.state
            w = np.where(fine_public[2],w,0)
            delta = noise*np.linalg.norm(clean)
            Y = clean + w*(delta/np.linalg.norm(w))
            for key, side in zip(keys,coarse):
                noise_rng.bit_generator.state = mask_state
                B,S,_,grid,radius,k = make_acquisition(side,electrical,top,noise_rng,
                                                      tx=tx,rx=rx,rotate=rotate)
                mask = fine_public[2]
                meta = dict(object_id=oid, role=role, fine=fine, coarse=side, electrical=electrical,
                            array=top, tx=tx, rx=rx, noise_override=noise, seed=seed, delta=delta)
                if role == "repair_dev" and index<3:
                    meta.update(host=.1,sigma=float(delta/np.sqrt(int(mask.sum()))))
                _atomic_npz(directory/"online"/(key+".npz"), B=B,S=S,Y=Y,mask=mask,
                            centers=grid,radius=radius,k0=k,metadata=np.asarray(json.dumps(meta)))
                truth, support, _ = make_material(role,index,side)
                _atomic_npz(directory/"truth"/(key+".npz"), material=truth,support=support)
                _atomic_json(directory/"forward"/(key+".json"), solve_receipt)
                roster["ids"].append(key)
                print(f"GENERATED {key} forward={solve_receipt['wall_s']:.3f}s",flush=True)
    roster["generation_failures"] = errors
    _atomic_json(directory/manifest_name,roster)
    return int(bool(errors))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=tuple(ROLES))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--count",type=int)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--gate",type=Path)
    parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--manifest-name",default="manifest.json")
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    defaults={"development":4,"repair_dev":12,"pressure":8,"train":1536,"validation":192,
              "gain_development":8,"gain_confirmation":8}
    count=args.count or defaults[args.role]
    return generate(args.out,args.role,count,args.device,args.gate,offset=args.offset,
                    manifest_name=args.manifest_name)


if __name__=="__main__":
    raise SystemExit(main())
