"""Theorem 6: all diagonal ternary loads on the two artificial binary twins."""
from itertools import product
from scipy.special import ndtr, ndtri
from third_state import table,lift
from network import upper_jac
from common import *
def independent_lift(geo):
    with np.load(CACHE/'witness'/(geo+'_binary_37.npz'),allow_pickle=False) as z:
        k,j,l,u,v,s=[z[x] for x in ('Kfull','K2','K3','U','V','S')]
        scale=.1*np.sqrt(216)/float(z['thermal_sigma'])
        a,b=np.unique(z['nominal2'])
    with np.load(PARENT/geo/'legal.npz',allow_pickle=False) as w:
        ii=np.setdiff1d(range(12),w['p4_active'])
    e=np.eye(len(s))
    h=np.array([np.outer(e[i]-a*s[:,i],e[i]-b*s[:,i]) for i in ii])
    h=upper((h+h.transpose(0,2,1))*.5).T
    target=np.block([[h.real,-h.imag],[h.imag,h.real]])
    vv=np.linalg.qr(np.linalg.lstsq(k,target,rcond=1e-12)[0])[0]
    basis=np.linalg.qr(l@u)[0]
    def gain(r,conditioned):
        m=l@r
        if conditioned:m-=basis@(basis.T@m)
        return np.linalg.norm(m,2)*scale
    return dict(geometry=geo,sin_angle=np.linalg.norm(vv-v@(v.T@vv),2),
                binary_null_rel=np.linalg.norm(j@vv)/np.linalg.norm(j),
                raw_from_svd=gain(v,False),raw_from_network=gain(vv,False),
                cond_from_svd=gain(v,True),cond_from_network=gain(vv,True))

def peak_ternary(geo):
    with np.load(CACHE/'witness'/(geo+'_binary_37.npz'),allow_pickle=False) as z:
        s,k,v=z['S'],z['Kfull'],z['V']
        scale=.1*np.sqrt(216)/float(z['thermal_sigma'])
        levels=np.unique(z['nominal3'])
        js=z['K3']@v
    with np.load(PARENT/geo/'legal.npz',allow_pickle=False) as w:active=w['p4_active']
    R,I=np.split(k@v,2)
    dS=lift(len(s))@(R+1j*I)
    idx=np.array(list(product(range(3),repeat=8)))
    vals=[]
    for i in range(0,len(idx),96):
        g=levels[idx[i:i+96]]
        h=upper_jac(load(s,active,g,dS)[1])
        mat=np.concatenate((h.real,h.imag),axis=1)
        vals.extend(np.linalg.svd(mat,compute_uv=False)[:,0])
    h=np.array(vals)*scale
    D=h.max()
    original=np.linalg.norm(js,2)*scale
    assert np.sqrt(20)*D>=original
    save(CACHE/'witness'/(geo+'_all_tangents.npz'),level_ids=idx+1,levels=levels,
         single_gain=h)
    return dict(geometry=geo,design='13-37',extra_dim=v.shape[1],original20=original,
                single_max=D,max_code=''.join(map(str,idx[np.argmax(h)]+1)),
                maximum20=np.sqrt(20)*D,one_mode_min_exposures=int(np.ceil(1/D**2)))

def bench(geo):
    with np.load(CACHE/'witness'/(geo+'_binary_37.npz'),allow_pickle=False) as z:
        x,y,s,t,a,noise=[z[k] for k in ('x','y','S','S1','nominal3','thermal_sigma')]
    with np.load(PARENT/geo/'legal.npz',allow_pickle=False) as w:active=w['p4_active']
    def norms(c):
        d=upper(load(t,active,c)[0]-load(s,active,c)[0])
        return linalg.norm(d,axis=1)/float(noise)
    levels=np.unique(a)
    idx=np.array(list(product(range(3),repeat=8)))
    peaks=np.concatenate(
        [norms(levels[idx[i:i+128]]) for i in range(0,len(idx),128)])
    original=norms(a)
    D=peaks.max()
    n=len(a)
    best=np.sqrt(n)*D
    r=linalg.norm(original)
    gap=linalg.norm(x-y)
    assert len(peaks)==6561 and 0<r<=best*(1+1e-12)
    save(CACHE/'witness'/(geo+'_all_codes.npz'),level_ids=idx+1,levels=levels,
         delta_norms_sigma=peaks,original_norms_sigma=original)
    return dict(geometry=geo,material_gap=gap,radius=gap/2,observations=n,
                max_code=''.join(map(str,idx[np.argmax(peaks)]+1)),max_one_sigma=D,
                original_sigma=r,optimal_sigma=best,original_accuracy=ndtr(r/2),
                best_accuracy=ndtr(best/2),error_floor=ndtr(-best/2),
                exposures95=int(np.ceil((2*ndtri(.95)/D)**2)),
                sigma_per_real_axis=float(noise))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        table('optimal_code.csv',[bench(g) for g in GEOS])
        table('independent_lift.csv',[independent_lift(g) for g in GEOS])
        table('peak_ternary.csv',[peak_ternary(g) for g in GEOS])
