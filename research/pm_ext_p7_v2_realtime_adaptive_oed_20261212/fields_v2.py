"""Post-seal, open-domain field replay and finite-pool sensitivity ceilings.

Uses the parent SciPy FFT solver, without the controller's fast kernels. No
field diagnostic can change the observed data, schedules, or final estimates.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
for name in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
import numpy as np
from scipy.linalg import cho_solve
from study import (W, U, TARGETS, SPARSE, OBJECTS, FIT_FREQS, SNRS, KS, UPPER, ACTIVE_UPPER,
                   coded, load_states, source, panel, legal, save_csv, base)
from contract import ACTIVE
from network import load_transfer
from physics import Fixture, SIDE
from reconstruct import regularizer

OUT = U/"fields"
WORK = W/"fields"
WIRED = U/"wiring"
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(WIRED))
from ternary_audit import Census, add_bounds
from wire import Wiring, verify as verify_wiring
os.environ.setdefault("MPLCONFIGDIR", str(WORK/"mpl"))
N, NF, C, NP = 12, 24, 6, 544
FAMILIES = ("classic", "sparse")
POLICIES = ("empty", "network", "serial", "pipe", "random")
EXAMPLES = ("sparse_02", "sparse_05")
SCALE = ("wave", "amp24", "amp12", "local12")


def ratio(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def arr(path, keys=None):
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k] for k in f.files if keys is None or k in keys}


def local_templates(parts):
    """Amplitude per component, then three displacement modes per component."""
    n = parts.shape[1]
    h = SIDE/n
    modes = list(parts)
    for a in parts:
        v = np.pad(a, 1)
        gradients = np.gradient(v, h)
        modes += [-g[1:-1, 1:-1, 1:-1] for g in gradients]
    return np.stack([a.ravel() for a in modes], axis=1)


def cells():
    coords = np.indices((N,)*3).reshape(3, -1)//2
    return np.eye(C**3)[np.ravel_multi_index(coords, (C,)*3)]


def chart_basis(s, c, model, modes):
    """Real direction derivatives using bilinear E_oc, distinct from dS code."""
    E = c["fields"][:16].reshape(16, 3, -1).astype(complex)
    P = (np.eye(16)-s[:16,:16])/2
    A = P.T@E.reshape(16, -1)
    Q = np.stack([(A*np.tile(v, 3))@A.T for v in modes.T], axis=2)
    return (2*model.port_factor*model.alpha)*Q[UPPER]


def power_maps(s, c, f, gamma, x, response):
    """Independent field and material derivative check for each loaded state."""
    eoc = c["fields"][:16].reshape(16, -1).astype(complex)
    i, j = ACTIVE_UPPER
    E2 = np.zeros((len(gamma), N**3))
    defects = []
    for start in range(0, len(gamma), 12):
        q = slice(start, start+12)
        L = load_transfer(s, ACTIVE, gamma[q])
        I = (np.eye(16)-s)@L
        current_error = ratio((np.eye(16)+c["impedance"][:16,:16])@I, 2*L)
        E = (I.swapaxes(1, 2)@eoc).reshape(len(I), 4, 3, -1)
        E2[q] = (abs(E)**2).sum(axis=2).mean(axis=1)
        # Check the tangent for a multiplicative contrast perturbation.
        alpha = np.einsum("kicv,kicv,v->ki", E[:,i], E[:,j], x)
        alpha *= .5*f.port_factor*f.alpha
        defects.append((current_error, ratio(alpha, response[q])))
    return E2, np.max(defects, axis=0)


def quadratic_features(p, template, count):
    q = (p @ template).reshape(count, 10, -1)
    return q.real.swapaxes(-1,-2) @ q.real + q.imag.swapaxes(-1,-2) @ q.imag


class ExtraConnection:
    """At most two new preselected four-drive connections, both using archive loads."""
    def __init__(self,target,archive_codes,offset):
        self.books={}
        self.rows={}
        self.offset=offset
        self.target=target
        for snr in SNRS:
            packet=arr(W/"wiring"/"legal"/f"{target}_s{snr}_k24_wire.npz",
                       {"active","codes","sigma","passive"})
            active=tuple(packet["active"])
            np.testing.assert_array_equal(packet["codes"],archive_codes)
            if active not in self.rows:
                wr=Wiring(active)
                np.testing.assert_array_equal(packet["passive"],wr.passive)
                j=24*len(self.rows)
                self.rows[active]=(wr,slice(j,j+24))
            sl=self.rows[active][1]
            packet["idx"]=np.arange(sl.start,sl.stop)+offset
            self.books[snr]=packet
        self.count=24*len(self.rows)
        self.g={name:np.zeros(self.count) for name in SCALE}
        self.F={}

    def accumulate(self,n,s,gamma,template,*,blank=None,voxel_gram=None):
        m=template.shape[-1]//4
        if n not in self.F:
            self.F[n]=np.zeros((self.count,4*m,4*m))
        for wr,sl in self.rows.values():
            y,j=wr(s,gamma,derivative=True)
            assert ratio(y,wr.direct(s,gamma))<1.e-10
            f=quadratic_features(j,template,24)
            self.F[n][sl]+=f
            self.g[f"amp{n}"][sl]+=f[:,:m,:m].sum(axis=(1,2))
            if n==12:
                tr=np.einsum("bi,bi->b",j@voxel_gram,j.conj())
                self.g["local12"][sl]+=tr.real.reshape(24,10).sum(axis=1)
            else:
                assert n==24
                i,k=ACTIVE_UPPER
                self.g["wave"][sl]+=(abs((y-wr(blank,gamma))[:,i,k])**2).sum(axis=1)

    def compare(self,books,g,F12,F24,best,anchor,existing):
        """Use the wire baseline as denominator. All upper bounds still use fixed drives."""
        assert len(F12)==len(F24)==self.offset
        gc={k:np.concatenate([v,self.g[k]]) for k,v in g.items()}
        a=np.concatenate([F12,self.F[12]])
        b=np.concatenate([F24,self.F[24]])
        metrics,limits,ratios=[],[],[]
        for snr in SNRS:
            book=self.books[snr]
            w0=base(snr,24)[1]**-2
            row=dict(target=self.target,panel=panel(self.target),snr=snr,k=24)
            values=score_book(book,gc,a,b,w0)
            metrics.append(dict(**row,arm="wire",**values))
            chosen=[v for (s,k,arm),v in books.items() if s==snr and k==24 and arm!="archive"]
            caps=ceilings(book,gc,a,b,w0,chosen)
            add_bounds(caps,book["idx"],gc,b,best,anchor)
            limits.append(dict(**row,reference="wire",**caps))
            for score in existing:
                if score["snr"]!=snr or score["k"]!=24:
                    continue
                q={}
                for metric in (*SCALE,"pos12","pos24"):
                    for suffix in ("","_equal"):
                        key=metric+suffix
                        r=score[key]/values[key]
                        q[key]=1/r if metric.startswith("pos") else r
                        if score["arm"]!="archive":
                            assert 0<q[key]<=caps[metric+"_topk"]+1.e-8
                        if metric in ("wave","amp24","pos24"):
                            assert 0<q[key]<=caps[metric+"_ternary_topk"]+1.e-8
                ratios.append(dict(**row,arm=score["arm"],reference="wire",**q))
        return metrics,limits,ratios


def physics_at_truth(target, vault, codes, selected, extra=None):
    """Four actual RLC-loaded frequencies on each grid. Never reads H1/H2."""
    fine, x = vault["x_fine"], vault["x_projected"]
    sparse = "fraction_coarse" in vault
    if sparse:
        parts12 = vault["fraction_coarse"]*vault["core_values"][:,None,None,None]
        parts24 = vault["fraction_fine"]*vault["core_values"][:,None,None,None]
    else:
        parts12, parts24 = x[None], fine[None]
    np.testing.assert_allclose(parts12.sum(axis=0), x, atol=1.e-12)
    np.testing.assert_allclose(parts24.sum(axis=0), fine, atol=1.e-12)
    template12, template24 = map(local_templates, (parts12, parts24))
    m = len(parts12)
    block = cells()
    target_mask = (x.ravel() >= .30)
    roi = block.T@target_mask.astype(float)
    q = len(codes)
    tree = Census(WORK,4*m)
    F12 = np.zeros((q,4*m,4*m))
    F24 = np.zeros_like(F12)
    g = dict(wave=np.zeros(q), local12=np.zeros(q))
    energy = np.zeros((len(selected), N**3))
    blocks = np.empty((len(selected), 80, C**3), dtype=float)
    diagnostics = []
    for fi,freq in enumerate(FIT_FREQS):
        started, cpu = perf_counter(), process_time()
        gamma = load_states(codes, freq, vault["tolerance"])
        f = Fixture(N, freq, fft_workers=1)
        s, ds, c, r12 = f.evaluate(x.ravel(), jac=True)
        weights = coded(s, gamma, derivative=True)[1]
        deriv = ds[UPPER]
        sm = deriv @ template12
        d12 = ratio(sm, chart_basis(s, c, f, template12))
        F12 += quadratic_features(weights, sm, q)
        # Trace of the local voxel Fisher via a 136x136 Gram.
        restricted = deriv[:,target_mask]
        a = restricted @ restricted.conj().T
        if extra is not None:
            extra.accumulate(12,s,gamma[NP:],sm,voxel_gram=a)
        tr = np.einsum("bi,bi->b", weights@a, weights.conj())
        g["local12"] += tr.real.reshape(q, 10).sum(axis=1)
        # Independent 216-block material posterior at the true projected state.
        sub = weights.reshape(q,10,-1)[selected]
        j = sub@(deriv@block)
        blocks[:,fi*20:fi*20+10] = j.real
        blocks[:,fi*20+10:fi*20+20] = j.imag
        maps, (curr_err, map_err) = power_maps(
            s, c, f, gamma[selected], x.ravel(), (sub@sm[:,:m]).sum(axis=-1))
        energy += maps/len(FIT_FREQS)
        del c, ds, sub, weights, deriv
        # Re-solve only the sixteen ordinary columns on the fine grid.
        fine_model = Fixture(NF, freq, fine=True, fft_workers=1)
        sf, _, cf, r24 = fine_model.evaluate(fine.ravel())
        archived = vault["fine_s"][fi,:16,:16]
        sf_err = ratio(sf, archived)
        jf = chart_basis(sf, cf, fine_model, template24)
        # Independent 24^3 amplitude contraction in the impedance chart.
        field = cf["fields"].reshape(16,-1).astype(complex)
        dZ = fine_model.port_factor*fine_model.alpha*((field*np.tile(fine.ravel(),3))@field.T)
        G = np.linalg.inv(np.eye(16)+cf["impedance"])
        independent = (2*G@dZ@G)[UPPER]
        amp_diff = ratio(jf[:,:m].sum(axis=1), independent)
        tree.add(archived, fine_model.background_S, jf, freq, vault["tolerance"])
        if extra is not None:
            extra.accumulate(24,archived,gamma[NP:],jf,blank=fine_model.background_S)
        _, weights = coded(archived, gamma, derivative=True)
        F24 += quadratic_features(weights, jf, q)
        yfine = coded(archived, gamma)
        y0 = coded(fine_model.background_S, gamma)
        i,j = ACTIVE_UPPER
        g["wave"] += (abs((yfine-y0)[:,i,j])**2).sum(axis=1)
        old_error = ratio(yfine[NP:], vault["coded_clean"][fi])
        residuals = [r12,r24,curr_err,map_err,d12,sf_err,old_error,amp_diff]
        if not np.isfinite(residuals).all() or max(residuals)>1.e-5:
            raise ArithmeticError(f"{target} {freq}: failed independent replay {residuals}")
        diagnostics.append(dict(target=target,panel=panel(target),freq=freq,wall_s=perf_counter()-started,
                                cpu_s=process_time()-cpu,resid_12=r12,resid_24=r24,
                                current_err=curr_err,field_jac_err=map_err,template_jac_err=d12,
                                ref_s_err=sf_err,archive_err=old_error,amplitude24_err=amp_diff))
        del cf, f, fine_model, weights
    for density,F in (("amp12", F12), ("amp24", F24)):
        g[density] = F[:,:m,:m].sum(axis=(1,2))
    power = energy*(1+x.ravel()[None,:])/4
    if any(np.min(v) < 0 or not np.isfinite(v).all() for v in g.values()):
        raise ArithmeticError("Invalid per-code score")
    whole = tree.finish(target, codes, g, F24)
    return g, F12, F24, blocks, energy, power, roi, diagnostics, whole


def loc(F):
    """RMS displacement standard deviation for a frozen linearized template."""
    m = len(F)//4
    Cinv = cho_solve((np.linalg.cholesky(F),True),np.eye(len(F)),check_finite=True)
    return np.sqrt(np.trace(Cinv[m:,m:])/m)


def score_book(book, g, F12, F24, w0):
    ids = book["idx"]
    w = book["sigma"]**-2
    if (w>w0*(1+1.e-10)).any() or np.min(w)<=0:
        raise ValueError("The controller did not follow the paid dwell schedule")
    metrics = {}
    for name, value in g.items():
        metrics[name] = float(np.sqrt(w @ value[ids]))
        metrics[name+"_equal"] = float(np.sqrt(w0 * value[ids].sum()))
    for n,F in (("12",F12), ("24",F24)):
        M = np.tensordot(w, F[ids], axes=1)
        metrics["pos"+n] = loc(M)
        metrics["pos"+n+"_equal"] = loc(w0*F[ids].sum(axis=0))
    return metrics


def ceilings(reference, g, F12, F24, w0, chosen):
    """Caps versus the scheduled static baseline; candidates are pool entries."""
    ids = reference["idx"]
    k = len(ids)
    np.testing.assert_allclose(reference["sigma"]**-2, w0, rtol=1e-10)
    cap = {}
    for name,v in g.items():
        rank = np.argsort(-v[:NP], kind="stable")
        den = v[ids].sum()
        cap[name+"_topk"] = np.sqrt(v[rank[:k]].sum()/den)
        cap[name+"_alltime"] = np.sqrt(k*v[rank[0]]/den)
    for n,F in (("12",F12), ("24",F24)):
        f0 = F[ids].sum(axis=0)
        L = np.linalg.cholesky(f0)
        B = np.linalg.inv(L)
        T = B@F[:NP]@B.T
        mu = np.linalg.eigvalsh(T)[:,-1]
        cap["pos"+n+"_topk"] = np.sqrt(np.sort(mu)[-k:].sum())
        cap["pos"+n+"_alltime"] = np.sqrt(k*mu.max())
        cap["pos"+n+"_cond"] = np.linalg.cond(f0)
        # Directly check the Loewner and RMS inequalities on recorded policies.
        for a in chosen:
            S = a["idx"]
            w = a["sigma"]**-2/w0
            f = np.tensordot(w, F[S], axes=1)
            ratio_q = np.linalg.eigvalsh(B@f@B.T)[-1]
            assert ratio_q <= cap["pos"+n+"_topk"]**2+1e-8
            assert loc(f0)/loc(f) <= np.sqrt(ratio_q)+1e-8
    return cap


def read_books(target, codes):
    books = {}
    for snr in SNRS:
        for k in KS:
            for arm in POLICIES+(("archive","biased","hard","sharp","uniform") if k==24 else ()):
                keys = {"codes", "sigma", "pool_id", "prefix", "committed", "posterior",
                        "var_before", "var_after"}
                book = arr(legal(target,snr,k,arm),keys)
                ids = np.arange(NP,NP+24) if arm=="archive" else book["pool_id"].astype(int)
                assert ids.shape==(k,) and len(np.unique(ids))==k
                assert np.min(ids)>=0 and (arm=="archive" or np.max(ids)<NP)
                np.testing.assert_array_equal(codes[ids], book["codes"])
                book["sigma"] = np.broadcast_to(book["sigma"], (k,))
                book["idx"] = ids
                books[(snr,k,arm)] = book
    return books


def estimate_variance(precision):
    L = np.linalg.cholesky(precision)
    return np.diag(cho_solve((L,True), np.eye(C**3), check_finite=False)).copy()


def record_batch(target, snr, arm, book, pos, blocks, e2, power, x, roi):
    """Cumulative expected variance using the real projected tangent."""
    block = cells()
    reg = regularizer(N)@block
    precision = reg.T@reg
    before = estimate_variance(precision)
    initial = before.copy()
    # Group proportions of the 12^3 truth inside each 6^3 block.
    roi = roi/8
    target_mask = (x.ravel()>=.30)
    frames = []
    records = []
    for r in range(0,24,4):
        s = slice(r,r+4)
        ids = pos[book["idx"][s]]
        w = book["sigma"][s]**-2
        b = (blocks[ids]*np.sqrt(w[:,None,None])).reshape(-1, C**3)
        precision += b.T@b
        after = estimate_variance(precision)
        intensity = (w@e2[ids])/w.sum()
        field = (w@power[ids])/w.sum()
        decision = arm in ("serial", "pipe", "hard", "biased", "sharp") and r >= (8 if arm=="pipe" else 4)
        if decision:
            n = r//4 - (2 if arm=="pipe" else 1)
            available = int(book["prefix"][n])
            assert available==r-(4 if arm=="pipe" else 0)
            if "committed" in book:
                assert int(book["committed"][n])==r
            prob = book["posterior"][n]
            v0 = book["var_before"][n]
            v1 = book["var_after"][n]
            assert abs(prob.sum()-1)<1.e-8
        else:
            available = 0
            prob = np.ones(C**3)/C**3
            v0 = v1 = np.zeros_like(prob)
        records.append(dict(target=target,panel=panel(target),snr=snr,k=24,arm=arm,
                            batch_end=r+4,observed_at_choice=available,adaptive=int(decision),
                            total_intensity=intensity.mean(),total_electric=field.mean(),
                            intensity_share=intensity[target_mask].sum()/intensity.sum(),
                            electric_share=field[target_mask].sum()/field.sum(),
                            roi_var=after@roi/roi.sum(),roi_var_over_prior=after@roi/(initial@roi),
                            var_drop=1-(after@roi)/(before@roi),
                            global_var=after.mean(),global_var_drop=1-after.sum()/before.sum(),
                            probability_on_support=prob@roi if decision else "",
                            proxy_var_before=v0@roi/roi.sum() if decision else "",
                            proxy_var_after=v1@roi/roi.sum() if decision else ""))
        frames.append(dict(target=target,snr=snr,arm=arm,batch_end=r+4,observed_at_choice=available,
                           intensity=intensity.reshape((N,)*3).astype("f4"),
                           electric=field.reshape((N,)*3).astype("f4"),
                           true_variance=after.reshape((C,)*3),prior=initial.reshape((C,)*3),
                           locator=prob.reshape((C,)*3),proxy_before=v0.reshape((C,)*3),
                           proxy_after=v1.reshape((C,)*3)))
        before = after
    return records, frames


def geometry_audit(target, v):
    """Verify geometric support and shared coded streams without disclosing centers."""
    volume = v["fraction_fine"].sum(axis=0).mean()
    assert np.allclose(v["fraction_coarse"].mean(axis=(1,2,3)), v["fraction_fine"].mean(axis=(1,2,3)))
    assert .03 <= volume <= .08
    assert np.all(v["core_masks"].sum(axis=(1,2,3))>0)
    np.testing.assert_array_equal(v["support_fine"], v["x_fine"]>=.30)
    np.testing.assert_array_equal(v["support_mask"], v["x_projected"]>=.30)
    original = TARGETS[SPARSE.index(target)]
    archived = arr(source(original)/"vault"/(original+".npz"),["coded_clean","tolerance"])
    np.testing.assert_array_equal(archived["tolerance"],v["tolerance"])
    keys = [key for snr in SNRS for key in (f"coded_{snr}",f"coded_sigma_{snr}")]
    observations = arr(source(target)/"legal"/(target+".npz"),keys)
    old = arr(source(original)/"legal"/(original+".npz"),keys)
    differences = []
    for snr in SNRS:
        sigma = observations[f"coded_sigma_{snr}"]
        np.testing.assert_array_equal(sigma,old[f"coded_sigma_{snr}"])
        new_z = (observations[f"coded_{snr}"]-v["coded_clean"])/sigma
        old_z = (old[f"coded_{snr}"]-archived["coded_clean"])/sigma
        differences.append(float(abs(new_z-old_z).max()))
    assert max(differences)<1.e-9
    return dict(target=target, fraction_exact=v["fractions"].sum(),fraction_sampled=volume,
                above_030_fine=v["support_fine"].mean(), above_030_coarse=v["support_mask"].mean(),
                core_voxels=v["core_masks"].sum(), core_count=len(v["core_masks"]),
                parent_session=original,max_coded_noise_error=max(differences))


def compare(target, books, g, F12, F24, best, anchor):
    rows, limits, ratios = [], [], []
    for snr in SNRS:
        for k in KS:
            detail = {arm:v for (s,l,arm),v in books.items() if (s,l)==(snr,k)}
            score = {}
            w0 = base(snr,k)[1]**-2
            label = dict(target=target,panel=panel(target),snr=snr,k=k)
            for arm,book in detail.items():
                value = score_book(book,g,F12,F24,w0)
                score[arm] = value
                rows.append(dict(**label,arm=arm,**value))
            for ref in ("empty","network","random")+(("archive","uniform") if k==24 else ()):
                selected = [v for name,v in detail.items() if name!="archive"]
                caps = ceilings(detail[ref],g,F12,F24,w0,selected)
                add_bounds(caps,detail[ref]["idx"],g,F24,best,anchor)
                limits.append(dict(**label,reference=ref,**caps))
                for arm,value in score.items():
                    if arm=="archive":
                        continue
                    q = {}
                    for field in (*SCALE,"pos12","pos24"):
                        for suffix in ("","_equal"):
                            s = field+suffix
                            raw = value[s]/score[ref][s]
                            q[s] = 1/raw if field.startswith("pos") else raw
                            if not (0 < q[s] <= caps[field+"_topk"]+1.e-8):
                                raise ArithmeticError(f"Ceiling violated for {target}, {arm}, {s}")
                    ratios.append(dict(**label,arm=arm,reference=ref,**q))
    return rows,limits,ratios


def summarize(ratios, bounds, wiring=False):
    """Two SNRs averaged within object, then objects equally on the log scale."""
    figures = []
    for family in FAMILIES:
        for k in ((24,) if wiring else KS):
            family_bounds=[r for r in bounds if r["panel"]==family and r["k"]==k]
            references=("wire",) if wiring else ("empty","network","random")+(("archive","uniform") if k==24 else ())
            for reference in references:
                cond=[r for r in family_bounds if r["reference"]==reference]
                chosen=[r for r in ratios if r["panel"]==family and r["k"]==k and r["reference"]==reference]
                for metric in (*SCALE,"pos12","pos24"):
                    policies=("serial","pipe","sharp","biased","hard","uniform")
                    if wiring:
                        policies+=("archive","random","empty","network")
                    for name in policies:
                        match=[r for r in chosen if r["arm"]==name]
                        if not match:
                            continue
                        assert len(match)==len(cond)==12
                        v=np.array([r[metric] for r in match],dtype=float)
                        eq=np.array([r[metric+"_equal"] for r in match],dtype=float)
                        top=np.array([r[metric+"_topk"] for r in cond],dtype=float)
                        free=np.array([r[metric+"_alltime"] for r in cond],dtype=float)
                        obj=np.array([np.exp(np.mean([np.log(float(r[metric])) for r in match if r["target"]==t]))
                                      for t in dict.fromkeys(r["target"] for r in match)])
                        assert len(obj)==6
                        full_bounds = {}
                        if metric in ("amp24","wave","pos24"):
                            for lim in ("topk","alltime"):
                                all_scores = np.asarray([r[metric+"_ternary_"+lim] for r in cond],dtype=float)
                                full_bounds["ternary_"+lim+"_geo"] = np.exp(np.log(all_scores).mean())
                                full_bounds["ternary_"+lim+"_max"] = all_scores.max()
                        else:
                            full_bounds = dict(ternary_topk_geo="",ternary_topk_max="",
                                               ternary_alltime_geo="",ternary_alltime_max="")
                        figures.append(dict(panel=family,k=k,reference=reference,metric=metric,arm=name,
                                            geometric_mean=np.exp(np.log(obj).mean()),
                                            equal_dwell_mean=np.exp(np.log(eq).mean()),
                                            min_ratio=v.min(),max_ratio=v.max(),objects_improved=int((obj>1+1e-9).sum()),
                                            topk_geo=np.exp(np.log(top).mean()),topk_max=top.max(),
                                            alltime_geo=np.exp(np.log(free).mean()),alltime_max=free.max(),**full_bounds))
    return figures


def compression(solutions,limits,best):
    """Short-scan attainable scores and caps divided by a fixed 24-code comparator."""
    rows=[]
    names=("wave","amp24","pos24")
    for snr in SNRS:
        results={(z["arm"],z["k"]):z for z in solutions if z["snr"]==snr}
        for cap in limits:
            if cap["snr"]!=snr or cap["k"]!=24 or cap["reference"]=="uniform":
                continue
            ref=cap["reference"]
            den=results[ref,24]
            for k in KS:
                scale=(base(snr,24)[1]/base(snr,k)[1])**2
                for metric in names:
                    v=best[metric]
                    b=cap[metric+"_ternary_alltime"]
                    upper=b*np.sqrt(k*scale/24)
                    tight=b*np.sqrt(v[:k].sum()*scale/(24*v[0]))
                    if k==24:
                        np.testing.assert_allclose(tight,cap[metric+"_ternary_topk"],rtol=1.e-12)
                    actual={}
                    for policy in ("serial","pipe"):
                        q=results[policy,k][metric]/den[metric]
                        actual[policy]=q if metric!="pos24" else 1/q
                    assert max(actual.values())<=tight+1.e-8 and tight<=upper+1.e-8
                    rows.append(dict(target=den["target"],panel=den["panel"],snr=snr,k=k,
                                     time_s=2*k,reference=ref,reference_k=24,metric=metric,
                                     relative_precision_budget=k*scale/24,
                                     ternary_equal=tight,ternary_free=upper,**actual))
    return rows


def feedback_comparison(ratios):
    """Separate load design, feedback at equal dwell, and actual time lost."""
    table=[]
    by_key={(r["target"],r["snr"],r["arm"],r["reference"]):r for r in ratios if r["k"]==24}
    for target in OBJECTS:
        for snr in SNRS:
            for ref in ("empty","network","archive"):
                static=by_key[target,snr,"uniform",ref]
                for arm in ("serial","pipe"):
                    policy=by_key[target,snr,arm,ref]
                    paired=by_key[target,snr,arm,"uniform"]
                    for field in ("wave","amp24","pos24","local12"):
                        gain=policy[field]
                        uniform=static[field]
                        feedback=paired[field+"_equal"]
                        time_effect=policy[field]/policy[field+"_equal"]
                        np.testing.assert_allclose(gain,uniform*feedback*time_effect,rtol=1.e-11)
                        table.append(dict(target=target,panel=panel(target),snr=snr,k=24,arm=arm,
                                          reference=ref,metric=field,vs_ref=gain,uniform_vs_ref=uniform,
                                          vs_uniform=paired[field],vs_uniform_equal=feedback,
                                          time_factor=time_effect,log_total=np.log(gain),log_static=np.log(uniform),
                                          log_feedback_equal=np.log(feedback),log_time=np.log(time_effect)))
    return table


def run():
    from assess import verify_all
    verify_all()
    verify_wiring()
    tic,cpu = perf_counter(),process_time()
    OUT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    cache = arr(W/"cache.npz",["pool","archive"])
    codes = np.concatenate([cache["pool"],cache["archive"]],axis=0)
    assert codes.shape==(NP+24,12) and len(np.unique(codes[:NP],axis=0))==NP
    arrays,diag,prices,limits,ratios,rounds,frames,geometry = {},[],[],[],[],[],[],[]
    arrays.update(codes=codes)
    census_rows, census_checks = [], []
    extra_rows,extra_caps,extra_rel=[],[],[]
    short_scans=[]
    for target in OBJECTS:
        start = perf_counter()
        keys = {"x_fine","x_projected","fine_s","coded_clean","tolerance","core_masks",
                "fraction_fine","fraction_coarse","core_values","support_mask","support_fine","fractions"}
        v = arr(source(target)/"vault"/(target+".npz"),keys)
        if target in SPARSE:
            geometry.append(geometry_audit(target,v))
        books = read_books(target,codes)
        sel = np.unique(np.concatenate([a["idx"] for (s,k,arm),a in books.items() if k==24]))
        index = np.full(len(codes),-1,int)
        index[sel] = np.arange(len(sel))
        extra=ExtraConnection(target,codes[NP:],len(codes))
        g,f12,f24,blocks,e2,power,roi,audit,whole = physics_at_truth(target,v,codes,sel,extra)
        best, anchor, winners, certificate = whole
        arrays[f"{target}__anchor"] = anchor
        census_rows.extend(winners)
        census_checks.append(certificate)
        diag.extend(audit)
        z,cap,rel = compare(target,books,g,f12,f24,best,anchor)
        more,more_caps,more_rel=extra.compare(books,g,f12,f24,best,anchor,z)
        extra_rows.extend(more)
        extra_caps.extend(more_caps)
        extra_rel.extend(more_rel)
        short_scans.extend(compression(z+more,cap+more_caps,best))
        prices.extend(z)
        limits.extend(cap)
        ratios.extend(rel)
        for h,values in dict(**g,F12=f12,F24=f24).items():
            arrays[f"{target}__{h}"] = values
        arrays[f"{target}__projected_outline"] = np.stack([
            np.any(v["x_projected"] >= .30, axis=a) for a in range(3)])
        for (snr,k,arm),book in books.items():
            if k!=24:
                continue
            row,fields = record_batch(target,snr,arm,book,index,blocks,e2,power,v["x_projected"],roi)
            rounds.extend(row)
            frames.extend(fields)
        del e2,power,blocks
        print(f"{target}  {len(sel)} loaded codes  {perf_counter()-start:.2f} s",flush=True)
    assert len(prices)==600 and len(rounds)==len(frames)==12*2*10*6
    assert len(extra_rows)==len(extra_caps)==24 and len(extra_rel)==240
    save_csv(OUT/"feedback.csv",feedback_comparison(ratios))
    assert len(short_scans)==12*2*5*4*3
    save_csv(OUT/"compression.csv",short_scans)
    save_csv(WIRED/"local_metrics.csv",extra_rows)
    save_csv(WIRED/"local_comparison.csv",extra_rel)
    save_csv(WIRED/"local_bounds.csv",extra_caps)
    save_csv(WIRED/"local_summary.csv",summarize(extra_rel,extra_caps,wiring=True))
    save_csv(OUT/"ternary_top24.csv",census_rows)
    save_csv(OUT/"ternary_checks.csv",census_checks)
    save_csv(OUT/"fine_grid_support.csv",geometry)
    save_csv(OUT/"replay_check.csv",diag)
    save_csv(OUT/"metrics.csv",prices)
    save_csv(OUT/"bounds.csv",limits)
    save_csv(OUT/"ratios.csv",ratios)
    save_csv(OUT/"summary.csv",summarize(ratios,limits))
    static = {(r["target"],r["snr"],r["batch_end"]):r for r in rounds if r["arm"]=="empty"}
    for row in rounds:
        other = static[row["target"],row["snr"],row["batch_end"]]
        for column in ("intensity_share","electric_share","var_drop","global_var_drop"):
            row[column+"_minus_empty_pp"] = 100*(row[column]-other[column])
        row["roi_var_vs_empty"] = row["roi_var"]/other["roi_var"]
    save_csv(OUT/"batches.csv",rounds)
    np.savez_compressed(OUT/"candidates.npz",**arrays)
    np.savez_compressed(OUT/"evolution.npz",**{k:np.stack([v[k] for v in frames]) for k in frames[0]})
    timing=dict(wall_s=perf_counter()-tic,cpu_s=process_time()-cpu,grid_states=2*len(diag),
                rows=len(rounds),metrics=len(prices),objects=len(OBJECTS))
    (OUT/"timing.json").write_text(json.dumps(timing,indent=2)+"\n")
    print(timing,flush=True)


INK, SLATE, DGRAY = "#162e43", "#465e70", "#8ba0af"
COLORS = {"serial":"#006e75","pipe":"#c95624","topk":"#6a557d","alltime":"#415970"}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"text.color":INK,
                         "xtick.color":SLATE,"ytick.color":SLATE, "axes.edgecolor":DGRAY,
                         "axes.labelcolor":SLATE,"axes.titlecolor":INK,
                         "axes.titleweight":"bold", "axes.titlesize":10.5, "pdf.fonttype":42})
    return plt


def export(fig, folder, name):
    import matplotlib.pyplot as plt
    fig.savefig(folder/f"{name}.png",dpi=215,facecolor="white")
    fig.savefig(folder/f"{name}.pdf",facecolor="white")
    plt.close(fig)


def draw_bounds(rows, folder, ref, all_codes=False):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    plt = style()
    fig, axes = plt.subplots(2,3,figsize=(11,6.1),sharex=True,sharey="col")
    fig.subplots_adjust(left=.093,right=.984,top=.76,bottom=.16,wspace=.26,hspace=.24)
    ref_label = "empty-field material D-opt" if ref=="empty" else "network Fisher D-opt"
    fig.text(.020,.944,"How much can code selection change local sensitivity?",weight="bold",size=15)
    population = "531,441 ternary codes" if all_codes else "544 candidate loads"
    fig.text(.020,.890,"Gain relative to "+ref_label+"     /     Four frequencies, "+population+
             "     /     Ratios expressed as percentage change",color=SLATE)
    labels = [("serial","Serial"),("pipe","Pipeline"),("topk","Equal-dwell bound*"),("alltime","Free-allocation bound*")]
    markers = ("o","s","D","^")
    handles=[Line2D([0],[0],color=COLORS[a],marker=m,ms=5,ls="-" if a=="serial" else "--" if a=="pipe" else ":",
                    mfc="white" if a=="pipe" else COLORS[a],label=text,linewidth=1.65) for (a,text),m in zip(labels,markers)]
    fig.legend(handles=handles,ncol=4,loc="upper center",bbox_to_anchor=(.54,.875),
               frameon=False,handlelength=2.3,columnspacing=2.5)
    metrics = (("wave","Target vs. empty"),("amp24","Contrast perturbation"),("pos24","Location precision"))
    for col,(metric,head) in enumerate(metrics):
        data = {(row["panel"],row["arm"],int(row["k"])):row for row in rows
                if row["metric"]==metric and row["reference"]==ref}
        for f,family in enumerate(FAMILIES):
            ax = axes[f,col]
            if not f:
                ax.set_title(head,pad=9)
            if col==0:
                ax.set_ylabel(("Classic" if family=="classic" else "Sparse")+"   /   gain (%)",weight="bold")
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y",linewidth=.65,color="#dfe7ed")
            ax.set_axisbelow(True)
            ax.axhline(0,color="#637888",linewidth=.95,zorder=1)
            lines = []
            for (a,l),m in zip(labels,markers):
                key = a+"_max" if a in ("topk","alltime") else "geometric_mean"
                if all_codes and a in ("topk","alltime"):
                    key = "ternary_"+key
                arm = a if a in ("serial","pipe") else "serial"
                values = 100*(np.array([float(data[family,arm,k][key]) for k in KS])-1)
                lines.append(values)
                ax.plot(KS,values,marker=m,ms=4.8,c=COLORS[a],
                        ls=":" if arm!=a else "--" if a=="pipe" else "-",
                        mfc="white" if a=="pipe" else COLORS[a],linewidth=1.5,zorder=3)
            ax.fill_between(KS,lines[2],lines[3],color="#e8e2ee",alpha=.64,zorder=.5)
            ax.set_xticks(KS)
            ax.tick_params(length=3)
            ax.margins(x=.075,y=.15)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,symmetric=False))
            if f:
                ax.set_xlabel("Number of codes")
    fig.text(.02,.05,"Serial and pipeline curves average six objects and two paired SNRs geometrically."
             "  * Upper curves show the largest bound across those trials.",size=8.2,color=SLATE)
    fig.text(.02,.019,"The first two columns use matched-filter SNR. Location precision uses inverse RMS"
             " displacement uncertainty for a local template with unknown amplitudes.",size=8.2,color=SLATE)
    export(fig,folder,("ternary_" if all_codes else "ceiling_")+ref)


def cube_faces(a, collapse="mean"):
    op = np.sum if collapse=="sum" else np.mean
    return [op(a,axis=j) for j in range(3)]


def cube(ax, faces, outlines, cmap, norm, *, opaque=False):
    """Orthographic volume marginals on three faces. No smoothing or resampling."""
    from matplotlib.collections import PolyCollection, LineCollection
    from matplotlib import colormaps
    norm_cmap = colormaps.get_cmap(cmap)
    axes = np.array([[.8660254,-.5],[-.8660254,-.5],[0.,1.]])
    def plane(coords,dim):
        uv = np.asarray(coords)
        return axes[dim]+uv@np.delete(axes,dim,axis=0)
    corners = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    edges = []
    outline_lines = []
    for dim,f in enumerate(faces):
        n = f.shape[0]
        grid = np.indices((n,n)).reshape(2,-1).T
        polys = plane((grid[:,None,:]+corners[None,:,:])/n,dim)
        cols = norm_cmap(norm(f.ravel()))
        ax.add_collection(PolyCollection(polys,facecolors=cols,edgecolors=cols,antialiased=False,
                                         linewidth=.23,rasterized=True))
        square = plane(corners,dim)
        edges.extend(zip(square,np.roll(square,-1,axis=0)))
        mask = outlines[dim]
        outline = np.pad(mask.astype(int),1)
        segments = []
        for along in (0,1):
            coords = np.argwhere(np.diff(outline,axis=along)!=0)
            coords[:,1-along]-=1
            other=coords.copy()
            other[:,1-along]+=1
            segments.append(np.stack((coords,other),axis=1)/len(mask))
        outline_lines.extend(plane(np.concatenate(segments),dim))
    ax.add_collection(LineCollection(edges,colors="#d6e2e9",linewidths=.45,alpha=.85))
    ax.add_collection(LineCollection(outline_lines,colors="#162530",linewidths=1.27,alpha=.82))
    ax.add_collection(LineCollection(outline_lines,colors="#f8ffff" if opaque else "#faffff",linewidths=.55))
    ax.set_xlim(-.9,.9)
    ax.set_ylim(-1.02,1.02)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_evolution(maps, outlines, rows, folder):
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MaxNLocator
    from matplotlib.cm import ScalarMappable
    plt = style()
    ix = {(str(t),int(sn),str(a),int(k)):i for i,(t,sn,a,k) in enumerate(zip(
        maps["target"],maps["snr"],maps["arm"],maps["batch_end"]))}
    series = {}
    sample = []
    for target in EXAMPLES:
        for arm in ("serial","pipe"):
            all_rows = []
            for k in range(4,25,4):
                n = ix[target,70,arm,k]
                ref = ix[target,70,"empty",k]
                assert int(rows[n]["batch_end"])==k and rows[n]["target"]==target
                assert str(rows[n]["arm"])==arm
                macro = np.array(cube_faces(maps["locator"][n],"sum"))*C**2
                electric = np.array(cube_faces(maps["electric"][n]))
                ref_en = np.array(cube_faces(maps["electric"][ref]))
                post = np.array(cube_faces(maps["true_variance"][n]))
                initial = np.array(cube_faces(maps["prior"][n]))
                values = np.array([np.log10(macro.clip(1.e-10))],dtype=float)
                layers = [values[0],10*np.log10(electric),10*np.log10(electric/ref_en),
                          np.log10(post/initial)]
                all_rows.append((layers,rows[n]))
                sample.append(layers)
            series[(target,arm)] = all_rows
    scales = []
    for r in range(4):
        a = np.stack([v[r] for v in sample])
        if r in (0,2):
            hi = max(.0025,np.ceil(abs(a).max()*1000)/1000)
            scales.append(Normalize(-hi,hi))
        else:
            scales.append(Normalize(np.floor(a.min()*10)/10,np.ceil(a.max()*10)/10))
    colors=("PuOr_r","magma","RdBu_r","viridis")
    names=("Location\nweight","Electric\nenergy","Energy vs.\nstatic","Posterior\nvariance")
    units=("log₁₀ vs. uniform","dB, model units","dB change","log₁₀ vs. prior")
    for (target,arm),items in series.items():
        fig = plt.figure(figsize=(12.5,8))
        grids = fig.add_gridspec(4,6,left=.138,right=.912,bottom=.142,top=.821,hspace=.035,wspace=.018)
        subject = "Single anomaly" if target==EXAMPLES[0] else "Two anomalies"
        design = "Serial" if arm=="serial" else "One-batch pipeline"
        fig.text(.023,.953,subject+"   /   "+design+" illumination",size=15.2,weight="bold")
        fig.text(.023,.914,target.replace("_"," ").title()+"     /     70 dB     /     24 codes in 48 s"
                 "     /     Three orthogonal projections per volume     /     Outlines mark the true support",
                 size=9.3,color=SLATE)
        for r in range(4):
            for col,(layers,row) in enumerate(items):
                ax=fig.add_subplot(grids[r,col])
                cube(ax,layers[r],outlines[target],colors[r],scales[r],opaque=r==1)
                pos=ax.get_position()
                center=(pos.x0+pos.x1)/2
                if r==0:
                    fig.text(center,.864,f"Codes {col*4+1}–{(col+1)*4}",size=10,weight="bold",ha="center")
                    sub = f"{row['observed_at_choice']} observed" if int(row["adaptive"]) else "Fixed exploration"
                    fig.text(center,.841,sub,color=SLATE,size=8.3,ha="center")
                if r==3:
                    d=float(row["electric_share_minus_empty_pp"])
                    fig.text(center,.119,f"{d:+.3f} pp" if abs(d)>.0005 else "≈ 0 pp",size=9.2,
                             color=INK,weight="bold",ha="center")
            y=(pos.y0+pos.y1)/2
            fig.text(.022,y+.005,names[r],va="center",size=10.6,weight="bold",linespacing=1.18)
            fig.text(.022,y-.045,units[r],va="center",color=SLATE,size=8.5)
            cax = fig.add_axes((.926,pos.y0+.015,.009,pos.height-.03))
            cb=fig.colorbar(ScalarMappable(norm=scales[r],cmap=colors[r]),cax=cax)
            cb.locator=MaxNLocator(nbins=4,min_n_ticks=3)
            cb.update_ticks()
            cb.outline.set_visible(False)
            cb.ax.tick_params(length=2,labelsize=7.9,pad=2)
        fig.text(.022,.119,"ROI share Δ",weight="bold",size=9.2)
        fig.text(.023,.073,"Energy is averaged over this batch at the true projected material. The third row and ROI share compare"
                 " the same four slots of the static empty-field D-opt design.",size=8.7,color=SLATE)
        fig.text(.023,.042,"The top row shows the controller’s weight at selection. The bottom row uses an independent full"
                 " 216-block Fisher covariance after the displayed batch, at the true projection.",
                 size=8.7,color=SLATE)
        export(fig,folder,"evolution_"+target+"_"+arm)


def render(folder):
    with (folder/"summary.csv").open() as f:
        summary=list(csv.DictReader(f))
    for ref in ("empty","network"):
        draw_bounds(summary,folder,ref)
        draw_bounds(summary,folder,ref,all_codes=True)
    z=arr(folder/"evolution.npz")
    with (folder/"batches.csv").open() as f:
        rows=list(csv.DictReader(f))
    with np.load(folder/"candidates.npz") as f:
        outlines={t:f[t+"__projected_outline"] for t in EXAMPLES}
    draw_evolution(z,outlines,rows,folder)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only",action="store_true")
    args=parser.parse_args()
    if not args.render_only:
        run()
    render(OUT)
