"""Match the exact clean norm disclosed by the noise radius, then construct a shared reading."""
from pathlib import Path
from time import process_time,perf_counter
import csv
import numpy as np
from scipy.optimize import brentq
from astra_modal_check import cylinder_field


def run():
    root=Path(__file__).resolve().parent
    angle=np.arange(80)*2*np.pi/80
    shell_levels=np.linspace(0,3,301)
    rows,arrays=[],{}
    wall,cpu=perf_counter(),process_time()
    for size in (1,2.5,4,6):
        def field(core,shell):
            return cylinder_field(2*np.pi*size,.5,shell*(1+.05j),.9,angle,[0.],.34,core*(1+.05j),incident_sign=-1).ravel()
        base=field(0,2)
        alternatives=np.array([field(.5,s) for s in shell_levels])
        for aperture,n in ((360,80),(180,40),(90,20)):
            ix=(np.arange(n)[:,None]-np.arange(n))%80
            weights=np.bincount(ix.ravel(),minlength=80)
            y0=base[ix]
            norm0=np.linalg.norm(y0)
            def gap(s):
                v=field(.5,s)
                return np.dot(weights,abs(v)**2)/norm0**2-1
            gaps=abs(alternatives)**2@weights/norm0**2-1
            roots=[]
            for i in np.flatnonzero(gaps[:-1]*gaps[1:]<0):
                s=brentq(gap,shell_levels[i],shell_levels[i+1],xtol=1.e-14)
                y1=field(.5,s)[ix]
                roots.append((np.linalg.norm(y1-y0)/(2*norm0),s,i,y1))
            if not roots:
                rows.append(dict(size=size,aperture=aperture,roots=0));continue
            threshold,s,i,y1=min(roots,key=lambda item:item[0])
            row=dict(size=size,aperture=aperture,roots=len(roots),shell_alt=s,bracket_lo=shell_levels[i],
                     bracket_hi=shell_levels[i+1],norm_equation_lo=gaps[i],norm_equation_hi=gaps[i+1],
                     rel_clean_norm_difference=abs(np.linalg.norm(y1)/norm0-1),core_delta=.5,
                     min_relative_radius=threshold)
            for rho in (.01,.10,.25):
                if threshold>rho:
                    continue
                radius=rho*norm0
                delta=y1-y0
                y=(y0+y1)/2+1j*np.sqrt(radius**2-(np.linalg.norm(delta)/2)**2)*delta/np.linalg.norm(delta)
                key=f'D{size}_A{aperture}_N{rho}'
                arrays[f'{key}_F0']=y0
                arrays[f'{key}_F1']=y1
                arrays[f'{key}_Y']=y
                row[f'ratio0_{rho}']=np.linalg.norm(y-y0)/radius
                row[f'ratio1_{rho}']=np.linalg.norm(y-y1)/radius
            rows.append(row)
        keys=list(dict.fromkeys(key for r in rows for key in r))
        with (root/'astra_equal_norm.csv').open('w') as f:
            wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rows)
        np.savez_compressed(root/'astra_equal_norm.npz',**arrays)
    print('wall/cpu',perf_counter()-wall,process_time()-cpu)
if __name__=='__main__':
    run()
