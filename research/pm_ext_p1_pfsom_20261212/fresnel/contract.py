"""Frozen 24³/48³ Fresnel inputs and CPU solver. No measured held data in the fitting process."""
import os
from pathlib import Path
import sys
from time import perf_counter
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.sparse.linalg import LinearOperator, bicgstab

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = ROOT / "research/port_maxwell_full_audit_remediation_20261211"
SOURCE = ROOT / "research/port_maxwell_gpu_fresnel_20261207/refine"
OLD = ROOT / ".artifacts/port_maxwell_gpu_fresnel_20261207"
VIEW = "iop_processed"
ONLINE = OLD / "online_verified" / VIEW
OUT = ROOT / ".artifacts" / HERE.parent.name / HERE.name
TARGETS = ("target-01", "target-03")
METHODS = ("dbim", "som", "tsom")
TONES = tuple(f for f in range(4000,7251,250) if f != 5250)
HI = (7500,7750,8000)
sys.path[:0] = [str(PARENT), str(SOURCE)]
from d_fresnel_forward import AuditedCpuState
from fresnel_dbim import StateSolution, Calibration, _BudgetReached, wave_number
from kernel3 import Kernel3


def angle_mask(keys):
    tx = keys[:,1] == 0
    rx = keys[:,3] % 60 == 0
    return np.select([tx & rx, tx, rx], ["both", "source", "receiver"], default="train")


def split():
    """Offline-only angular split. Place no withheld samples in generated online packet."""
    from fresnel_dbim import load_online
    dest = OUT / "split"
    dest.mkdir(exist_ok=True, parents=True)
    for case in TARGETS:
        keys,y,_ = load_online(ONLINE,case,Calibration.load(ONLINE/"calibration.json"))
        selected = keys[:,0] == 4000
        kk, yy = keys[selected], y[selected]
        mask = angle_mask(kk) == "train"
        np.savez(dest / f"{case}.npz",keys=kk[mask], waveform=yy[mask], design=kk[~mask])


class OriginalState(AuditedCpuState):
    """Keep the original CPU stencil and FP64 check. Stop BiCGSTAB by RHS.

    The batched parent tests convergence once per eight iterations. Very weak
    fitted materials converge in fewer steps. If a column misses the audited
    threshold, the original group solver is used for this column alone.
    """
    def __init__(self, f, geom, deadline=np.inf):
        super().__init__(Kernel3(geom.n,side=geom.width_m,k=wave_number(f)))
        self.deadline = deadline
        self.counts["fallback_rhs"] = 0
        self.counts["physical_rhs"] = 0
        self.counts["aux_forward"] = 0
        self.counts["aux_adjoint"] = 0
        # No invocation of Kernel3.apply() is needed after copying its two symbols.
        del self.kernel.hat_h, self.kernel.hat

    def check(self):
        if perf_counter() >= self.deadline:
            raise _BudgetReached

    def auxiliary(self, a, adj=False):
        # fresnel_cie_block converts [voxel*3,source] to the batched
        # [source,3,x,y,z] physical layout before calling us.
        assert a.shape[1:] == (3,)+(self.kernel.n,)*3
        answer = np.empty_like(a)
        self.counts["aux_adjoint" if adj else "aux_forward"] += len(a)
        for i in range(0,len(a),3):
            self.check()
            s = slice(i,i+3)
            w = np.ascontiguousarray(a[s].reshape(len(a[s]),-1))
            v = self.green(w.conj()).conj() if adj else self.green(w)
            answer[s] = v.reshape(a[s].shape)
        return answer

    def solve(self, contrast, incident, *, mode_ids):
        n = self.kernel.n
        chi = np.tile(np.asarray(contrast,dtype=np.complex128).ravel(),3)
        p = (1/(1-chi*self.kernel.self_term)).astype(np.complex64)
        c = chi.astype(np.complex64)
        def apply(z):
            self.check()
            j = p*z
            return j-c*self.green(j[None,:])[0]
        op = LinearOperator((len(c),len(c)),matvec=apply,dtype=np.complex64)
        currents = np.empty(incident.shape,dtype=np.complex128)
        totals = np.empty_like(currents)
        residuals = np.empty(len(mode_ids))
        for i, mode in enumerate(mode_ids):
            self.check()
            self.counts["physical_rhs"] += 1
            inc = incident[i].ravel().astype(np.complex128)
            b = chi*inc
            with np.errstate(all="ignore"):
                z,status = bicgstab(op,b.astype(np.complex64),rtol=2.0e-6,atol=0.,maxiter=60)
                j = (p*z).astype(np.complex128)
                g = self.green(j[None,:])[0]
                rho = np.linalg.norm(j-chi*(g+inc))/max(np.linalg.norm(b),1e-30)
            if not np.isfinite(rho) or rho > 1.e-5:
                self.counts["fallback_rhs"] += 1
                sol = super().solve(contrast,incident[i:i+1],mode_ids=(mode,))
                j = sol.current[0].ravel()
                rho = sol.original_residual[0]
                total = sol.total[0].ravel()
            else:
                total = g+inc
            currents[i] = j.reshape(3,n,n,n)
            totals[i] = total.reshape(3,n,n,n)
            residuals[i] = rho
        if not (np.all(np.isfinite(residuals)) and np.max(residuals)<=1e-5):
            raise ArithmeticError("Original VIE residual failed")
        # Audit the original VIE in FP64. DBIM uses its frozen complex64
        # port arrays. Sealed wave predictions use complex128 port arrays.
        return StateSolution(currents,totals,residuals)


if __name__ == "__main__":
    split()
