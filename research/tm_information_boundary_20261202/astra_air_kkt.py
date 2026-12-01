"""Can the box leave air downhill when the truth-strength ray points uphill?"""
from experiment_io import ARTIFACT,HERE,load_observation,write_csv
from specimens import render
import numpy as np


def run():
    rows=[]
    for diameter in (2.5,4,6):
        for aperture in (360,90):
            case=f'tm01__d{diameter:.1f}__a{aperture}__n10'.replace('.','p')
            obs=load_observation(ARTIFACT,case)
            op=obs.op()
            state=op.state(np.zeros(op.n))
            norm=np.linalg.norm(obs.y)
            grad=op.jtp(state,-obs.y)/norm**2
            m=render('tm01',op.side).m.ravel()
            ray=grad@m
            desc=np.maximum(-grad,0)
            d=op.jvp(state,desc)
            # Steepest descent minimizer for the Born quadratic model, followed by full-wave backtracking.
            denominator=(np.linalg.norm(d)/norm)**2
            t=-(grad@desc)/denominator if denominator>0 else 0.
            for backtrack in range(30):
                proposed=np.clip(t*desc,0,3)
                final_sse=(np.linalg.norm(op.forward(proposed)-obs.y)/norm)**2
                if t==0 or final_sse<1: break
                t/=2
            rows.append(dict(case=case,side=op.side,air_ray_slope_normalized=ray,
                             negative_pixel_fraction=np.mean(grad<0),negative_within_shell=np.mean(grad[m>1]<0),
                             peak_normalized_step=proposed.max(),step_material_rms=np.sqrt(np.mean(proposed**2)),
                             backtracks=backtrack,full_wave_relative_SSE_gain=1-final_sse))
    write_csv(HERE/'astra_air_kkt.csv',rows)
if __name__=='__main__':
    run()
