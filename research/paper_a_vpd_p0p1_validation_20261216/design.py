"""Acquisition and offline assessment constants. All lengths in 100 mm."""
from pathlib import Path
import sys,numpy as np
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D/'source'),str(D/'source/vpd_evidence')]
import field as fld
L0=np.array([1.,1.075,.95])
L1=np.array([1.24,.88,.82])
def freq(L):return 1.49896229*np.linalg.norm(1/L[:2])
RATIOS={'II':[.997,1.002,1.007,1.012,1.017,1.022],'III':[.997,1.022,1.067,1.10,1.185,1.246]}
R=np.unique(sum(RATIOS.values(),[])+[1.318])
IX={b:np.searchsorted(R,a+[1.318]) for b,a in RATIOS.items()}
def set_box(L):
    fld.L=np.asarray(L);fld.fc=freq(fld.L)
def save(path,**kw):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,**kw)
    tmp.replace(path)
