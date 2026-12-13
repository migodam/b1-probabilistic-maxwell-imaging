"""Online-only fitting. Uses legal y and empty impedance. No data from offline/."""
import argparse
from scipy.optimize import minimize_scalar
from numpy.polynomial import chebyshev
from common import *
from pmchwt import Layers
from fft_vie import Volume
from point import Point,transformer

ARMS=('S6','V16','P6','C6','T6')
LEVELS={'T6':(6,13),'P6':(6,13),'S6':(6,13),'C6':(6,13)}
SAMPLES=17
UNIT=np.cos((np.arange(SAMPLES)+.5)*np.pi/SAMPLES)
GRID=np.linspace(-1.,1.,33)
LOW,HIGH=1.5,5.
def eps(x): return (LOW+HIGH)/2+(HIGH-LOW)*x/2-.04j


def optimize(op,labels,y,sigma,name):
    nodes=np.array([train(op.solve(eps(x)),name) for x in UNIT])
    poly=chebyshev.chebfit(UNIT,nodes,SAMPLES-1)
    coarse=chebyshev.chebval(GRID,poly).T
    out=[]
    for key,obs in zip(labels,y):
        noise=sigma
        choose=lambda f: float(np.mean(abs((f-obs)/noise)**2))
        values=np.mean(abs((coarse-obs)/noise)**2,axis=1)
        j=int(np.argmin(values))
        result=minimize_scalar(lambda x:choose(chebyshev.chebval(x,poly)),method='bounded',
                               bounds=(GRID[max(j-1,0)],GRID[min(j+1,len(GRID)-1)]),
                               options={'xatol':2e-8,'maxiter':55})
        v=float(result.x if result.fun<values[j] else GRID[j])
        e=eps(v)
        z,state,err=op.solve(e,details=True)
        raw=train(z,name)
        check=validate(z)
        trial=dict(id=key,eps_real=e.real,fit_sigma=np.sqrt(choose(raw)),residual=err,
                   interp_sigma=RMS((raw-chebyshev.chebval(v,poly))/noise),evals=result.nfev,
                   stop=result.message,**check)
        out.append((trial,z))
    return out


def fit(arm,name):
    start=Cost()
    assert arm in ARMS
    legal=load(LEGAL/(name+'.npz'))
    assert set(legal)=={'y','sigma','z0','l','ix','w'}
    assert all(np.allclose(a,b) for a,b in zip(settings(name),(legal['l'],legal['ix'],legal['w'])))
    m=Point(name) if arm in ('P6','C6','T6') else Metal(name)
    if arm=='T6': m.J=m.J@transformer(m.z0,legal['z0'])
    if arm in ['T6','C6']: m.z0=legal['z0']
    if arm!='P6': assert REL(m.z0,legal['z0'])<1e-10
    obs=legal['y']
    sigma=legal['sigma']
    candidates=library()
    estimates=np.empty((len(candidates),len(IDS),12,12),complex)
    parameters=np.zeros((len(candidates),len(IDS)))
    values=np.full_like(parameters,np.inf)
    trials=[]
    spent=[]
    layers=None
    for j,p in enumerate(candidates):
        tick=Cost()
        if arm in LEVELS:
            if j%9==0:
                layers=Layers(p,*LEVELS[arm])
            op=layers.couple(p,m)
            dof=layers.dof
        else:
            op=Volume(m,p,int(arm[1:]),max_order=96,blocked=True)
            dof=op.dof
        prep=tick.read()
        for i,(record,z) in enumerate(optimize(op,IDS,obs,sigma,name)):
            estimates[j,i]=z
            parameters[j,i]=record['eps_real']
            if record['residual']<=1e-7:
                values[j,i]=record['fit_sigma']
            trials.append(dict(arm=arm,candidate=j,dof=dof,**record))
        spent.append(dict(arm=arm,candidate=j,dof=dof,setup_s=prep['wall_s'],solves=op.calls,
                          fft_columns=getattr(op,'evaluations',0),arnoldi=getattr(op,'order',0),**tick.read()))
        print(arm,j,round(spent[-1]['wall_s'],3),'s',dof,'dof',flush=True)
        del op
    ii=np.argmin(values,axis=0)
    assert np.all(np.isfinite(values[ii,np.arange(len(IDS))]))
    kk=ii,np.arange(len(IDS))
    np.savez_compressed(DATA/(name+'_'+arm+'_sealed.npz'),index=ii,eps=parameters[kk]-.04j,geometry=candidates[ii],z=estimates[kk],
                        candidates=candidates,all_eps=parameters-.04j,all_z=estimates,fit_sigma=values,z0=m.z0)
    table(DATA/(name+'_'+arm+'_trials.csv'),trials)
    table(DATA/(name+'_'+arm+'_account.csv'),spent)
    dump(DATA/(name+'_'+arm+'_cost.json'),dict(arm=arm,metal=m.info,**start.read()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=ARMS)
    p.add_argument('name',choices=['S1','S2'])
    args=p.parse_args()
    fit(args.arm,args.name)
