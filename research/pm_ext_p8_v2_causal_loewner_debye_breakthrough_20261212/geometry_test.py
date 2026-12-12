"""What follows from a grid RMS greater than the dispersion RMS? Oracle clean-wave test."""
import numpy as np
from scipy.special import log_ndtr
from b_model import CASES,RUN,HERE,contract
from b_control import direct,save_table,BLOCKS,SIGMA_REAL
def one(a,b):
    def whiten(x):
        v=x.ravel()/SIGMA_REAL
        return np.r_[v.real,v.imag]
    v,w=whiten(a),whiten(b)
    mag,rad=np.linalg.norm(v),np.linalg.norm(w)
    rho=v@w/(mag*rad)
    residual=v-w*((v@w)/(w@w))
    perp=np.linalg.norm(residual)
    np.testing.assert_allclose(perp**2,mag**2*(1-rho**2),rtol=2e-10)
    return dict(real_rows=len(v),distance=mag,radius=rad,relative_angle_cos=rho,
                separation_rms=mag/len(v)**.5,grid_rms=rad/len(v)**.5,
                ball_gap=max(mag-2*rad,0.),projected_distance=perp,
                log10_ideal_error=log_ndtr(-mag/2)/np.log(10.),
                log10_proj_error=log_ndtr(-perp/2)/np.log(10.))
def main():
    rows=[]
    for name in CASES:
        with np.load(RUN/'vault'/(name+'.npz')) as v:
            states={k:direct(v[k+'_s'],v['real_gamma']) for k in ['fine','constant','coarse','galerkin']}
        for grid in ('galerkin','coarse'):
            for g in BLOCKS:
                def flat(k):
                    y=states[k][g]
                    return contract.take_upper(y) if g in ('coded','h2') else y
                rows.append(dict(case=name,grid=grid,group=g,**one(flat('fine')-flat('constant'),flat('fine')-flat(grid))))
    save_table(HERE/'evidence/grid_geometry.csv',rows)
    for g in BLOCKS:
        f=[q for q in rows if q['group']==g and q['grid']=='galerkin']
        print(g,'nonintersecting',sum(t['ball_gap']>0 for t in f),'largest |cos|',max(abs(t['relative_angle_cos']) for t in f),'min perp',min(t['projected_distance'] for t in f))
if __name__=='__main__':main()
