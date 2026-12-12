"""Load the serial ternary Schur tree, then compare with direct 12-load solves."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
from contract import (ACTIVE, ACTIVE_UPPER, FIT_FREQS, UPPER, load_states, coded)

COUNT = 3**12
ORDER = np.r_[ACTIVE, np.setdiff1d(np.arange(16),ACTIVE)[::-1]]
BASE = 3**np.arange(11,-1,-1)
STATES = np.repeat(np.arange(3)[:,None],12,axis=1)


def digits(ids):
    return (np.asarray(ids)[:,None] // BASE[None]) % 3


def full(packed,d):
    a,b = np.triu_indices(d)
    out = np.empty((*packed.shape[:-1],d,d))
    out[...,a,b] = out[...,b,a] = packed
    return out


def relative(a,b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)


@lru_cache(maxsize=1)
def compile_tree(work):
    work.mkdir(exist_ok=True,parents=True)
    src = Path(__file__).with_name("ternary.cpp")
    lib = work/("ternary.dylib" if sys.platform=="darwin" else "ternary.so")
    flags = ["-dynamiclib"] if sys.platform=="darwin" else ["-shared","-fPIC"]
    subprocess.run([os.environ.get("CXX","c++"),"-O3","-std=c++17",
                    *flags,str(src),"-o",str(lib)],check=True)
    fn = ctypes.CDLL(str(lib)).pm_ternary
    comp = np.ctypeslib.ndpointer(np.complex128,flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    fn.argtypes = [comp]*4+[ctypes.c_int,real,real]
    fn.restype = ctypes.c_int
    return fn


class Census:
    def __init__(self, work, dims):
        self.fn = compile_tree(work)
        self.d = dims
        self.wave = np.zeros(COUNT)
        self.F = np.zeros((COUNT,dims*(dims+1)//2))
        self.inputs = []
        self.elapsed = 0.

    def add(self, s, blank, jf, freq, tolerance):
        t0 = perf_counter()
        deriv = np.empty((16,16,self.d),complex)
        deriv[UPPER] = deriv[UPPER[1],UPPER[0]] = jf
        gamma = load_states(STATES, freq, tolerance).T
        ix = np.ix_(ORDER,ORDER)
        args = [np.ascontiguousarray(v,dtype=complex) for v in (s[ix],blank[ix],deriv[ix],gamma)]
        assert all(a.shape==shape for a,shape in zip(args,((16,16),(16,16),(16,16,self.d),(12,3))))
        rc = self.fn(*args, self.d, self.wave, self.F)
        if rc!=0:
            raise RuntimeError("Unsupported derivative dimension")
        self.inputs.append((s,blank,jf,freq,tolerance))
        self.elapsed += perf_counter()-t0

    def direct(self, ids):
        codes = digits(ids)
        assert np.array_equal(codes@BASE,ids)
        F = np.zeros((len(ids),self.d,self.d))
        h = np.zeros(len(ids))
        assert tuple(v[3] for v in self.inputs)==FIT_FREQS
        for s,blank,jf,freq,tolerance in self.inputs:
            gamma = load_states(codes,freq,tolerance)
            y,ds = coded(s,gamma,derivative=True)
            y0 = coded(blank,gamma)
            j,k = ACTIVE_UPPER
            h += np.sum(np.abs((y-y0)[:,j,k])**2,axis=1)
            a = (ds@jf).reshape(len(ids),10,self.d)
            F += a.real.swapaxes(-1,-2)@a.real + a.imag.swapaxes(-1,-2)@a.imag
        return h,F

    def finish(self, target, codes, pooled_g, pooled_F):
        """Check every original code plus the strongest 24 of each criterion."""
        t0 = perf_counter()
        d = self.d
        if not np.isfinite(self.F).all() or not np.isfinite(self.wave).all():
            raise ArithmeticError("Non-finite code state")
        m = d//4
        b = np.r_[np.ones(m),np.zeros(d-m)]
        i,j = np.triu_indices(d)
        amp = self.F @ (b[i]*b[j]*(1+(i!=j).astype(float)))
        anchor = full(self.F.mean(axis=0),d)
        B = np.linalg.inv(np.linalg.cholesky(anchor))
        strength = np.empty(COUNT)
        for s in range(0, COUNT, 8192):
            batch = slice(s,s+8192)
            g = full(self.F[batch],d)
            strength[batch]=np.linalg.eigvalsh(B@g@B.T)[:,-1]
        values = dict(wave=self.wave,amp24=amp,pos24=strength)
        best, rows = {}, []
        groups = [np.array([0, COUNT-1, COUNT//2]), np.random.default_rng(71212289).choice(COUNT,96,replace=False)]
        for key,value in values.items():
            ids = np.argsort(-value,kind="stable")[:24]
            groups.append(ids)
            best[key] = value[ids].copy()
            for n,u in enumerate(ids):
                rows.append(dict(target=target,metric=key,rank=n+1,ternary_index=int(u),
                                 code="".join(str(v) for v in digits([u])[0]),score=value[u]))
        test = np.unique(np.concatenate(groups))
        h,f = self.direct(test)
        direct_amp = f[:,:m,:m].sum(axis=(1,2))
        direct_strength = np.linalg.eigvalsh(B@f@B.T)[:,-1]
        old = codes @ BASE
        gram = full(self.F[test],d)
        old_gram = full(self.F[old],d)
        err = dict(pool_wave=relative(self.wave[old],pooled_g["wave"]),
                   pool_F=relative(old_gram,pooled_F),
                   pool_amp=relative(amp[old],pooled_g["amp24"]),
                   spot_wave_max=(abs(self.wave[test]-h)/h).max(),
                   spot_amp_max=(abs(amp[test]-direct_amp)/direct_amp).max(),
                   spot_strength_max=(abs(strength[test]-direct_strength)/direct_strength).max(),
                   spot_F_max=(np.linalg.norm(gram-f,axis=(1,2))/np.linalg.norm(f,axis=(1,2))).max())
        if max(err.values())>2e-9 or not np.isfinite(list(err.values())).all():
            raise ArithmeticError(f"Direct-vs-tree failure {target}: {err}")
        log=dict(target=target,codes=COUNT,frequencies=len(self.inputs),dimensions=d,pool_direct=len(old),
                 extra_direct=len(test),tree_s=self.elapsed,postprocess_s=perf_counter()-t0,**err)
        return best, anchor, rows, log


def add_bounds(caps,ref_ids,g,F,best,anchor):
    k = len(ref_ids)
    for field in ("wave","amp24"):
        ref = g[field][ref_ids].sum()
        caps[field+"_ternary_topk"] = np.sqrt(best[field][:k].sum()/ref)
        caps[field+"_ternary_alltime"] = np.sqrt(k*best[field][0]/ref)
        assert caps[field+"_topk"] <= caps[field+"_ternary_topk"]+1e-8
    # G_i <= rho_i * anchor. Only the second generalized eigenproblem depends on the reference.
    R = F[ref_ids].sum(axis=0)
    B = np.linalg.inv(np.linalg.cholesky(R))
    factor = np.linalg.eigvalsh(B@anchor@B.T)[-1]
    caps["pos24_ternary_topk"] = np.sqrt(best["pos24"][:k].sum()*factor)
    caps["pos24_ternary_alltime"] = np.sqrt(k*best["pos24"][0]*factor)
    assert caps["pos24_topk"] <= caps["pos24_ternary_topk"]+1e-8
