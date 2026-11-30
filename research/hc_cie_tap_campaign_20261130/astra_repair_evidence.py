"""Reproduce development readouts, public geometry, archived candidates and fresh optical probes."""
from collections import Counter, defaultdict
import argparse
from pathlib import Path
import json

import numpy as np
import torch
from scipy import linalg

from campaign_inputs import _kernel
from gpu_solver import TorchGreen, material_seed, material_update
from physics_avl_cie import Budget, CurrentSpace, PhysicalContext, current_step, optical_depth
from synthetic_forward import load_generated

HERE = Path(__file__).resolve().parent
CHECKPOINTS = (1, 10, 50, 150, 300)


def alternatives(J, E, weights, lower, upper, beta, old, reg):
    """Derive both alternative conditional reads from the same public current/field."""
    A = (weights * E.abs().square()).sum(dim=1)
    C = (weights * (E.conj()*J).real).sum(dim=1)
    q = C / A.clamp_min(torch.finfo(A.dtype).tiny)
    V = (weights * (J-q[:, None]*E).abs().square()).sum(dim=1) / A.clamp_min(torch.finfo(A.dtype).tiny)
    u = q - lower
    rho = u.clamp_min(0) / (u.square() + V).clamp_min(torch.finfo(A.dtype).tiny).sqrt()
    t = lower + u.clamp_min(0)
    j_shrink = t[:, None]*E + rho[:, None]*(J-q[:, None]*E)
    j_linear = t[:, None]*E
    legacy = material_update(J, E, old, beta, weights, lower, upper, reg, Counter(), steps=3)
    shrink = material_update(j_shrink, E, old, beta, weights, lower, upper, reg, Counter(), steps=3)
    linear = material_update(j_linear, E, old, beta, weights, lower, upper, reg, Counter(), steps=3)
    expected = (t + beta*(rho.square()*V)/(1 + beta*t)).clamp(lower, upper)
    algebra_err = (material_seed(j_shrink, E, old, beta, weights, lower, upper) - expected).abs().max()
    pack = {k:v.detach().numpy() for k,v in dict(raw=legacy, shrink=shrink, straight=linear, q=q, V=V, rho=rho).items()}
    pack['algebra_absmax'] = float(algebra_err)
    return pack


@torch.no_grad()
def probe(case):
    budget = Budget()
    context = PhysicalContext(case, device='cpu', dtype=torch.complex128, budget=budget)
    j, groups = context._fresh_basis()
    m = torch.full((case.n,), max(0., case.lower), dtype=torch.float64)
    ds = optical_depth(case.k0*case.roi_L) / case.roi_L
    kk = _kernel(case.centers,case.shape,case.radius,case.k0 + 1j*ds)
    green = TorchGreen(kk, case.shape, Counter(), device='cpu', dtype=torch.complex128)
    space = CurrentSpace(case.shape, context.modes[0], groups, coefficient=False,
                         device='cpu', dtype=torch.complex128, counts=Counter())
    j = space.project(j)
    e = context.B + green.apply(j)
    raw_at = {}
    g = d = None
    for it in range(1,CHECKPOINTS[-1]+1):
        j, e, g, d, _ = current_step(j,e,m,g,d,beta=context.betas[0],greens=green,
                                     ports=context.ports,weights=context.ws,space=space,
                                     wd=context.wd,sourcewise=False)
        if it in CHECKPOINTS:
            raw_at[it] = alternatives(j,e,context.ws,case.lower,case.upper,context.betas[0],m,context.reg)
            m = torch.from_numpy(raw_at[it]['raw'])
        else:
            m = material_update(j,e,m,context.betas[0],context.ws,case.lower,case.upper,
                                context.reg,Counter(),steps=3)
    f = kk / np.where(case._kernel0 != 0, case._kernel0, 1)
    ratio = {str(i):[float(abs(f[i,0])),float(np.angle(f[i,0]))] for i in (0,1,case.shape[0]//2)}
    return raw_at, ratio


def summarize(p, truth, support):
    base = p['raw']
    gate = base > 2*np.maximum(p['q'],0)
    over = base > truth + 1
    q = {'legacy_above_coherent_bound_fraction':round(float(gate.mean()),4),
         'legacy_over_by_1_given_gate':round(float(over[gate].mean()),4) if gate.any() else None,
         'legacy_over_by_1_given_no_gate':round(float(over[~gate].mean()),4) if (~gate).any() else None,
         'algebra_absmax':p['algebra_absmax']}
    norm = np.linalg.norm(truth)
    for k in ('raw','shrink','straight'):
        diff=p[k]-truth
        q[k] = [round(float(np.linalg.norm(diff) / norm),5),round(float(np.linalg.norm(diff[support]) / norm),5),round(float(np.linalg.norm(diff[~support]) / norm),5)]
    return q


def development():
    data = HERE/'results/development'
    public = {}
    for path in sorted((data/'online').glob('*.npz')):
        key=path.stem
        case=load_generated(data,key)
        states, ratio=probe(case)
        public[key]=(states,ratio)
    for key,(states,ratio) in public.items():
        with np.load(data/'truth'/f'{key}.npz',allow_pickle=False) as tr:
            truth=tr['material']; support=tr['support'].astype(bool)
        print(json.dumps({'id':key,'kernel_abs_phase_lags':ratio,'steps':{i:summarize(p,truth,support) for i,p in states.items()}}))


def geometry():
    from campaign_inputs import AUSTRIA_IDS, FRESNEL_2005_IDS, R13_IDS, R14_IDS, STAGE1_BUNDLE, load_case

    fixtures = [load_generated(p.parents[1], p.stem) for p in sorted((HERE/'results/development/online').glob('*.npz'))]
    fixtures += [load_case(k, STAGE1_BUNDLE) for k in AUSTRIA_IDS + FRESNEL_2005_IDS + R13_IDS + R14_IDS]
    for case in fixtures:
        byrow = defaultdict(list)
        for r, live in enumerate(case.mask):
            if live.any():
                byrow[live.tobytes()].append(r)
        supported = energy = 0.
        for mask, rows in byrow.items():
            sources = np.frombuffer(mask, dtype=bool)
            u, sigma, _ = linalg.svd(case.B[:,sources],full_matrices=False,check_finite=False)
            q = u[:,sigma > sigma[0]*1.e-10]
            rec = case.S[rows].T
            overlap = q.conj().T @ rec
            supported += np.vdot(overlap,overlap).real
            energy += np.vdot(rec,rec).real
        concentration = supported/energy
        ratios = []
        for mask in {v.tobytes() for v in case.mask.T}:
            op = case.S[np.frombuffer(mask,dtype=bool)]
            if len(op) == 0:
                continue
            values = linalg.eigvalsh(op@op.conj().T,subset_by_index=(max(0,len(op)-15),len(op)-1),check_finite=False)
            sigma = np.sqrt(np.maximum(values,0))[::-1]
            retained = sigma[sigma >= .1*sigma[0]]
            if len(retained) and retained[0]>0:
                ratios.append(retained[-1]/retained[0])
        smallest = min(ratios,default=0.)
        green = case.green()
        gains = np.sum(abs(green.apply(case.B))**2,axis=0) / np.sum(abs(case.B)**2,axis=0)
        print(json.dumps(dict(id=case.id,public_source_coverage=concentration,operator_ratio=smallest,
                              lock_score=(1-concentration)*smallest**2,
                              embedded_norm=float(np.max(abs(green.spectrum))),illumination_gain=float(np.sqrt(gains.mean())))))


def archive():
    from campaign_inputs import R13_ROOT, R14_ROOT, R13_IDS, R14_IDS, load_truth
    from cpu_reference import score_material

    rows = defaultdict(list)
    for family, ids, root in [('r13',R13_IDS,R13_ROOT),('r14',R14_IDS,R14_ROOT)]:
        for obs in ids:
            truth = load_truth(obs).ravel()
            if family == 'r13':
                dirs = list((root/'RESULTS/confirmation_core48').glob(obs+'__*'))
                dirs += list((root/'RESULTS/confirmation_mechanism16').glob(obs+'__a_plus'))
                dirs += list((root/'supplement_aplus48/RESULTS/aplus48_extension32').glob(obs+'__a_plus'))
            else:
                dirs = list((root/'RESULTS/independent24_v1').glob(obs+'__*'))
            for directory in dirs:
                arm = directory.name.split('__')[-1]
                if arm not in {'cie','direct','dr','dual_cie','g19','a_plus','pair00','pair01','pair10','pair11','pair01_to11','global_dual'}:
                    continue
                for readout in ('primary','raw','corrected'):
                    file = directory/(readout+'.npz')
                    if file.is_file():
                        with np.load(file,allow_pickle=False) as arr:
                            mat = arr['m'].ravel() if 'm' in arr else arr['material'].ravel()
                        score = score_material(mat,truth,.1)
                        rows[family,arm,readout].append((score['rel_l2'], score['iou']))
    for (family,arm,readout), scores in sorted(rows.items()):
        l2, iou = np.asarray(scores).T
        print(json.dumps(dict(family=family,arm=arm,readout=readout,n=len(l2),HQ=int(np.sum((l2<=.5)&(iou>=.7))),
                              runaway=int(np.sum(l2>1.5)),median_L2=float(np.median(l2)))))


def prefix():
    """Select historical R13 proposal candidates by paid original objective and native iteration cap."""
    from campaign_inputs import R13_IDS,R13_ROOT,load_truth
    from cpu_reference import score_material

    rows=defaultdict(list)
    for obs in R13_IDS:
        truth=load_truth(obs)
        dirs=[R13_ROOT/'RESULTS/confirmation_core48'/f'{obs}__{a}' for a in ('cie','dr','g19')]
        dirs+=list((R13_ROOT/'RESULTS/confirmation_mechanism16').glob(obs+'__a_plus'))
        dirs+=list((R13_ROOT/'supplement_aplus48/RESULTS/aplus48_extension32').glob(obs+'__a_plus'))
        for directory in dirs:
            with np.load(directory/'CANDIDATES.npz',allow_pickle=False) as archive:
                materials=archive['m']
            items=[]
            for row in json.loads((directory/'HISTORY.json').read_text()):
                if row['phase'] not in ('initial','proposal') or not row['eligible'] or not row['legal']:
                    continue
                aux=row.get('auxiliary') or {}
                step=0 if row['phase']=='initial' else aux.get('global_iteration',aux.get('iteration'))
                if step is not None:
                    items.append((row,step))
            name=directory.name.split('__')[-1]
            for budget in (150,300,900):
                valid=[(row,step) for row,step in items if step<=budget]
                selected,step=min(valid,key=lambda entry:entry[0]['Phi'])
                scores=score_material(materials[selected['candidate']],truth,.1)
                rows[name,budget].append((scores['rel_l2'],scores['iou'],step,max(n for _,n in valid)))
    for (name,budget),entries in sorted(rows.items()):
        l2,iou,steps,latest=np.asarray(entries).T
        print(json.dumps(dict(arm=name,budget=budget,n=len(l2),high=int(np.sum((l2<=.5)&(iou>=.7))),
                              runaway=int(np.sum(l2>1.5)),median_l2=float(np.median(l2)),
                              median_selected_step=float(np.median(steps)),median_latest_step=float(np.median(latest)))))


def optical():
    """Fresh fixed-geometry, paired-contrast test of the DPCS q90 optical signal."""
    from campaign_inputs import _make_case
    from physics_avl_cie import receiver_modes
    from synthetic_forward import make_material,make_acquisition

    n_fine, n_coarse, ns, nr = 48, 32, 20, 40
    kL = 16.755160819145562
    for family in range(8):
        index = 800 + family
        rng = np.random.default_rng(np.random.SeedSequence([202611308413,11,index,901]))
        angle = rng.uniform(-np.pi/3,np.pi/3)
        noise = rng.standard_normal((nr,ns)) + 1j*rng.standard_normal((nr,ns))
        noise = noise / np.linalg.norm(noise)
        fine = make_acquisition(n_fine,kL/(2*np.pi),'full',rng,tx=ns,rx=nr,rotate=angle)
        coarse = make_acquisition(n_coarse,kL/(2*np.pi),'full',rng,tx=ns,rx=nr,rotate=angle)
        Bf,Sf,_,grid,radius,k=fine
        shape, support, _ = make_material('development',index,n_fine)
        shape = shape / np.max(shape)
        idx = np.flatnonzero(shape > 0)
        kernel = _kernel(grid,(n_fine,n_fine),radius,k)
        i,j = np.unravel_index(idx,(n_fine,n_fine))
        dense = kernel[(i[:,None]-i)%kernel.shape[0],(j[:,None]-j)%kernel.shape[1]]
        B,S,M,g,rad,k = coarse
        results=[]
        for contrast in (3.,4.5,6.):
            m = contrast*shape[idx]
            A = np.eye(len(m))-m[:,None]*dense
            rhs = m[:,None]*Bf[idx]
            j = linalg.solve(A,rhs,check_finite=False)
            state_err = np.max(np.linalg.norm(A@j-rhs,axis=0)/np.linalg.norm(rhs,axis=0))
            if state_err>1e-9:
                raise RuntimeError('Fresh public observation forward did not qualify')
            clean = Sf[:,idx]@j
            y = clean + .1*np.linalg.norm(clean)*noise
            case = _make_case('fresh_public','fresh_public','diagnostic','diagnostic',B,S,y,g,(n_coarse,)*2,rad,k,mask=M)
            jd,_ = receiver_modes(case,15,Counter())
            green = case.green()
            field = B+green.apply(jd)
            ws = 1/np.sum(np.abs(B)**2,axis=0)
            q = np.sum(ws*(field.conj()*jd).real,axis=1) / np.sum(ws*np.abs(field)**2,axis=1)
            q90 = float(np.quantile(q.clip(0),.9))
            gmax = float(np.max(abs(green.spectrum)))
            d = q90*gmax
            ga = case.green(1/case.roi_L)
            h = float(np.max(abs(ga.spectrum-green.spectrum))/gmax)
            results.append(dict(contrast=contrast,q90=q90,optical_index=d,depth=min(1.,1/max(d,1.)**2),
                                spectrum_shift_at_full_depth=h,spectral_born_bound=h*d*d,relative_state=state_err))
        print(json.dumps(dict(id=index,family=family,kL=kL,fill=float(support.mean()),rows=results)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', choices=('development','geometry','archive','optical','prefix'), default='development')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {'development':development, 'geometry':geometry,'archive':archive,'optical':optical,'prefix':prefix}[args.part]()


if __name__ == '__main__':
    main()
