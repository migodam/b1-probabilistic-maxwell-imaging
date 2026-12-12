"""Offline scores from complete chosen predictions only, never used for fitting."""
from scipy.stats import chi2
from scipy.spatial import cKDTree
from common import *
from pmchwt import sphere
from fit import ARMS
from fft_vie import occupied


def sealed():
    banks={arm:load(DATA/(arm+'_sealed.npz')) for arm in ARMS}
    for _,z in banks.items():
        assert z['z'].shape==(6,12,12)
        assert np.array_equal(z['index'],z['fit_sigma'].argmin(axis=0))
    return banks


def surface_points(p,u,w):
    g,dg=shape(u,p)
    ns=g[:,None]*u-(dg-(u*dg).sum(1)[:,None]*u)
    area=p[1]**2*g*la.norm(ns,axis=1)*w
    x=p[2:5]+p[1]*g[:,None]*u
    assert np.all(np.sum(ns*x,axis=1)>0)
    return x,area


def radial(p,u):
    """Exact radial intersection to bisection tolerance with common origin."""
    lo,hi=np.zeros(len(u)),np.full(len(u),.17)
    for _ in range(26):
        z=(lo+hi)/2
        inside=occupancy(u*z[:,None],p)
        lo[inside]=z[inside]
        hi[~inside]=z[~inside]
    return .5*(lo+hi)


def average_distance(x,weights,other,y):
    """Nearest-surface local refinement on the smooth parameterization."""
    idx=cKDTree(y).query(x)[1]
    d=y[idx]-other[2:5]
    u=d/la.norm(d,axis=1)[:,None]
    val=np.full(len(u),np.inf)
    for _ in range(12):
        g,dg=shape(u,other)
        rg=dg-np.sum(u*dg,1)[:,None]*u
        v=(x-other[2:5])/other[1]-g[:,None]*u
        val=np.minimum(val,la.norm(v,axis=1))
        vn=np.sum(v*u,1)[:,None]
        f=g[:,None]*(v-vn*u)+vn*rg
        # 2D tangent Gauss-Newton step, metric g^2 I + grad g grad g^T.
        delta=(f-rg*np.sum(f*rg,1)[:,None]/(g*g+np.sum(rg*rg,1))[:,None])/(g*g)[:,None]
        u+=delta
        u/=la.norm(u,axis=1)[:,None]
    return other[1]*np.average(val,weights=weights)


def volume_metrics(truth,estimate,intersect,ct,cp):
    interior=abs(ct-cp)**2*intersect+abs(ct)**2*max(0.,truth-intersect)
    background=abs(cp)**2*max(0.,estimate-intersect)
    return dict(chi=np.sqrt((interior+background)/truth)/abs(ct),
                inside=np.sqrt(interior/truth)/abs(ct),
                bg_rms=np.sqrt(background/(.24**3-truth)),
                iou=intersect/(truth+estimate-intersect),vol_ratio=estimate/truth,
                volume=estimate,true_volume=truth)


def material(p,eps,true,eps0,grid=None,nq=58):
    u,w=sphere(nq)
    x,a=surface_points(p,u,w)
    y,b=surface_points(true,u,w)
    assd=.5*(average_distance(x,a,true,y)+average_distance(y,b,p,x))
    r,t=radial(p,u),radial(true,u)
    vol=w@(r**3)/3
    truth=w@(t**3)/3
    common=w@(np.minimum(r,t)**3)/3
    assert abs(vol-w@(p[1]*shape(u,p)[0])**3/3)<5e-9
    assert abs(truth-w@(true[1]*shape(u,true)[0])**3/3)<5e-9
    ct,cp=eps0-1,eps-1
    result=dict(assd=assd,radial_rms=np.sqrt(w@(r-t)**2/(4*np.pi)),radius_error=abs(p[1]-true[1]),
                center_error=la.norm(p[2:5]-true[2:5]), family_ok=int(p[0]==true[0]),
                eps_error=abs(eps-eps0),**volume_metrics(truth,vol,common,ct,cp))
    if grid:
        occ=occupied(grid,p)
        pair=occupied(grid,true,sub=6)*occ
        h3=(.24/grid)**3
        native=volume_metrics(truth,occ.sum()*h3,pair.sum()*h3,ct,cp)
    else:
        native=volume_metrics(truth,vol,common,ct,cp)
    result.update({'native_'+k:v for k,v in native.items()})
    return result


def wave(z,legal,offline):
    z0=legal['z0']
    v,h=train(z),held(z)
    v0,h0=train(z0),held(z0)
    a=offline['clean']
    b=offline['clean_held']
    noise=2**.5*float(legal['sigma'])
    return dict(train_rel=REL(v-v0,a-v0),train_sigma=RMS(v-legal['y'])/noise,
                held_rel=REL(h-h0,b-h0),held_abs=RMS(h-b),
                held_signal=RMS(b-h0),held_sigma=RMS(h-offline['noisy_held'])/noise,
                held_clean_sigma=RMS(h-b)/noise,
                gate95=np.sqrt(chi2.ppf(.95,2*len(h))/(2*len(h))),
                all_rel=REL(full(z)-full(z0),full(offline['z'])-full(z0)),
                total_rel=REL(full(z),full(offline['z'])))


def main():
    t=Cost()
    frozen=sealed()
    cases=[]
    for i,key in enumerate(IDS):
        legal=load(LEGAL/(key+'.npz'))
        truth=load(OFFLINE/(key+'.npz'))
        for arm,z in frozen.items():
            p,e=z['geometry'][i],z['eps'][i]
            row=material(p,e,truth['p'],truth['eps'],grid=int(arm[1:]) if arm[0]=='V' else None)
            cases.append(dict(id=key,arm=arm,index=z['index'][i],**row,
                              **wave(z['z'][i],legal,truth)))
            assert abs(cases[-1]['train_sigma']-z['fit_sigma'][:,i].min()/np.sqrt(2))<1e-7
        print('scored',key,flush=True)
    table(DATA/'scores.csv',cases)
    dump(DATA/'score_cost.json',t.read())


if __name__=='__main__': main()
