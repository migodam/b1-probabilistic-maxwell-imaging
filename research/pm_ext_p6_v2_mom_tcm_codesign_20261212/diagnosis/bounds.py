"""Diagnostic only. Relax lower contrast for all fixtures on the original 6^3 data."""
from refit import *
def fit_bound(*args,**kwargs):
    assert kwargs['bounds']==(0,4)
    kwargs['bounds']=(-.30,4)
    return least_squares(*args,**kwargs)

def train():
    start=now()
    rows=[];outputs={}
    waves={name:read(OUT/f'{name}_train.npz') for name in NAMES}
    models={name:fixture(name) for name in NAMES}
    for j,obj in enumerate(CASES):
        for noise,reg in [('noise','both'),('noise','ridge'),('clean','both')]:
            for name in NAMES[j%3:]+NAMES[:j%3]:
                label=f'{name}_{j+1:02}_n6_{noise}_{reg}'
                t=now()
                y=waves[name][f'g6_{noise}'][j]
                with patch.object(old,'least_squares',fit_bound):
                    opt,w,h,peak=fit(models[name],D[name],y,reg)
                rows.append(dict(arm=name,object=obj,noise=noise,penalty=reg,key=label,
                    status=opt.status,nfev=opt.nfev,message=opt.message,peak_S=peak,cost=opt.cost,
                    solver_optimality=opt.optimality,obs_res=rms(w-y)/CSIG,**cost(t)))
                outputs[label+'_x']=opt.x;outputs[label+'_active']=w;outputs[label+'_hidden']=h
        print(j,obj,cost(start),flush=True)
    np.savez_compressed(OUT/'bounds_predictions.npz',**outputs)
    tab('bounds_log.csv',rows)
    receipt('bounds_train',start,capped=sum(r['status']==0 for r in rows))

def score():
    start=now()
    truth=parents()
    rows=[]
    ys=read(OUT/'bounds_predictions.npz')
    base=read(OUT/'refit_predictions.npz')
    for name in NAMES:
        m=fixture(name)
        d=D[name]
        legal,data,_,_=oldset(name)
        h0=data['held_empty']
        for r in csvfile('bounds_log.csv'):
            if r['arm']!=name:continue
            j=CASES.index(r['object'])
            for tag,arr,lo in [('p6',base,0.),('relaxed',ys,-.30)]:
                x=arr[r['key']+'_x']
                w,h=evaluate(m,d,x)
                assert rel(w,arr[r['key']+'_active'])<1.e-10 and rel(h,arr[r['key']+'_hidden'])<1.e-10
                rows.append(dict(arm=name,object=r['object'],noise=r['noise'],penalty=r['penalty'],bound=tag,key=r['key'],
                    **old.geometry(x.reshape((5,)*3),truth['fine'][j]),
                    hidden=rel(h-h0,data['held'][j]-h0),hidden_abs=rms(h-data['held'][j]),
                    active=rel(w-legal['blank'],data['target'][j]-legal['blank']),minimum=x.min(),
                    negative=int((x<0).sum()),at_bound=int((x<lo+1e-5).sum())))
    tab('bounds.csv',rows)
    tab('bounds_medians.csv',summary(rows,['arm','noise','penalty','bound'],list(rows[0])[6:]))
    receipt('bounds_score',start)

if __name__=='__main__':
    train()
    score()
