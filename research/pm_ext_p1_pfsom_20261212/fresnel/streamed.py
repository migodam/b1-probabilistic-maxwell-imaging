"""Memory-bounded readout. Accelerate FP32 inner products only. Original FP64 audits unchanged."""
from contract import np, OUT, HERE, OriginalState
from functools import lru_cache
from scipy.fft import fft,ifft
from ctypes import CDLL,c_void_p,c_size_t
import os
import subprocess
import sys


@lru_cache(maxsize=1)
def compiled():
    output = OUT/"dyadic_readout.so"
    src = HERE/"dyadic.c"
    try:
        if not output.exists() or src.stat().st_mtime>output.stat().st_mtime:
            tmp = output.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run(["cc","-std=c99","-O3","-fPIC","-ffp-contract=off",
                            "-dynamiclib" if sys.platform=="darwin" else "-shared",
                            str(src),"-o",str(tmp)],check=True)
            tmp.replace(output)
        op = CDLL(str(output)).apply_dyadic
        op.argtypes = (c_void_p,c_void_p,c_size_t)
        op.restype = None
        return op
    except (OSError,subprocess.CalledProcessError):
        return None


class ReadoutState(OriginalState):
    def __init__(self,*a):
        super().__init__(*a)
        self.action = compiled()
        self.counts["pruned_checked"] = False

    def green(self,rows):
        if self.action is None or rows.dtype!=np.complex64 or len(rows)!=1:
            return super().green(rows)
        n,p = self.kernel.n,self.kernel.pad
        # Only pad an axis when it is transformed. Discard its padded region
        # immediately after its inverse. This changes no retained product.
        x = rows.reshape(3,n,n,n)
        for ax in (1,2,3):
            x = fft(x,n=p,axis=ax)
        x = np.ascontiguousarray(x)
        assert self.symbol32.flags.c_contiguous and x.dtype==np.complex64
        assert x.shape==(3,p,p,p) and self.symbol32.shape==(6,p,p,p)
        self.action(x.ctypes.data,self.symbol32.ctypes.data,p**3)
        x = ifft(x,axis=3,overwrite_x=True)[:,:,:,:n]
        x = ifft(x,axis=2,overwrite_x=True)[:,:,:n,:]
        x = ifft(x,axis=1,overwrite_x=True)[:,:n,:,:]
        out = np.ascontiguousarray(x).reshape(1,-1)
        self.counts["fp32"] += 1
        if not self.counts["pruned_checked"]:
            raw = super().green(rows)
            err = np.linalg.norm(out-raw)/max(np.linalg.norm(raw),1.e-25)
            self.counts["pruned_relative"] = float(err)
            if err>2.e-6 or not np.isfinite(err):
                self.action = None
                return raw
            self.counts["pruned_checked"] = True
        return out
