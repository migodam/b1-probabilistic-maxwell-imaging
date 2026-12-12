"""Online-only fitting. Uses legal y and empty impedance. No data from offline/."""
import argparse
from scipy.optimize import minimize_scalar
from numpy.polynomial import chebyshev
from common import *
from pmchwt import Layers
from fft_vie import Volume

ARMS=('S4','V12','S6','V16')
LEVELS={'S4':(4,11),'S6':(6,13)}
SAMPLES=17
UNIT=np.cos((np.arange(SAMPLES)+.5)*np.pi/SAMPLES)
GRID=np.linspace(-1.,1.,33)
LOW,HIGH=1.5,5.
def eps(x): return (LOW+HIGH)/2+(HIGH-LOW)*x/2-.04j


def optimize(op,labels,y,sigma):
    nodes=np.array([train(op.solve(eps(x))) for x in UNIT])
    poly=chebyshev.chebfit(UNIT,nodes,SAMPLES-1)
    coarse=chebyshev.chebval(GRID,poly).T
    out=[]
    for key,obs,noise in zip(labels,y,sigma):
        choose=lambda f: float(np.mean(abs((f-obs)/noise)**2))
        values=np.mean(abs((coarse-obs)/noise)**2,axis=1)
        j=int(np.argmin(values))
        result=minimize_scalar(lambda x:choose(chebyshev.chebval(x,poly)),method='bounded',
                               bounds=(GRID[max(j-1,0)],GRID[min(j+1,len(GRID)-1)]),
                               options={'xatol':2e-8,'maxiter':55})
        v=float(result.x if result.fun<values[j] else GRID[j])
        e=eps(v)
        z,state,err=op.solve(e,details=True)
        raw=train(z)
        check=validate(z)
        trial=dict(id=key,eps_real=e.real,fit_sigma=np.sqrt(choose(raw)),residual=err,
                   interp_sigma=RMS(raw-chebyshev.chebval(v,poly))/noise,evals=result.nfev,
                   stop=result.message,**check)
        out.append((trial,z))
    return out


def fit(arm):
    start=Cost()
    assert arm in ARMS
    m=Metal((14,2))
    legal=[load(LEGAL/(i+'.npz')) for i in IDS]
    assert all(set(z)=={'y','sigma','z0'} and REL(m.z0,z['z0'])<1e-8 for z in legal)
    obs=np.array([z['y'] for z in legal])
    sigma=np.array([z['sigma'] for z in legal])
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
            op=Volume(m,p,int(arm[1:]))
            dof=op.dof
        prep=tick.read()
        for i,(record,z) in enumerate(optimize(op,IDS,obs,sigma)):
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
    np.savez_compressed(DATA/(arm+'_sealed.npz'),index=ii,eps=parameters[kk]-.04j,geometry=candidates[ii],z=estimates[kk],
                        candidates=candidates,all_eps=parameters-.04j,all_z=estimates,fit_sigma=values)
    table(DATA/(arm+'_trials.csv'),trials)
    table(DATA/(arm+'_account.csv'),spent)
    dump(DATA/(arm+'_cost.json'),dict(arm=arm,metal=m.info,**start.read()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=ARMS)
    fit(p.parse_args().arm)
