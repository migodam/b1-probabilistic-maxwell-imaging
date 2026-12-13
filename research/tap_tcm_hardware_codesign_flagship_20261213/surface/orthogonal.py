"""Mechanism counterfactual at true post-unsealing materials, not used for online fitting."""
from common import *
from point import transformer

def compare(name,z,z0,zr,r0):
    t=lambda w: train(w,name)
    gain=np.sqrt(np.repeat(settings(name)[-1],10))
    target=gain*(t(zr)-t(r0))
    delta=gain*(t(z)-t(z0))
    bare=full(zr)-full(r0)
    adj=z-z0+r0
    return dict(train=REL(delta,target),train_unweighted=REL(t(z)-t(z0),t(zr)-t(r0)),
                held=REL(held(z)-held(z0),held(zr)-held(r0)),
                all=REL(full(z)-full(z0),bare),total=REL(full(z),full(zr)),
                empty=REL(full(z0),full(r0)),
                cal_train=REL(gain*(t(adj)-t(r0)),target),
                cal_held=REL(held(adj)-held(r0),held(zr)-held(r0)),
                cal_all=REL(full(adj)-full(r0),bare),smax_measured=la.svdvals(full(z))[0],**validate(z))

def main(name):
    timer=Cost()
    groups=['coarse','fine','series','point','point8','wave','volume','fraction']
    data={}
    for label in groups:
        path=DATA/(name+'_cross_'+label)
        d=load(path.with_suffix('.npz'))
        for r in csv.DictReader(path.with_suffix('.csv').open()):
            demo=r['kind']
            data[(r['id'],demo)]=(d[r['id']+'_'+demo],d['z0'],int(r['dof']),int(r['metal']))
    rows=[]
    for k,key in enumerate(IDS):
        d=load(OFFLINE/(name+'_'+key+'.npz'))
        ref,z0=d['z'],d['z0']
        data[(key,'no_feedback')]=(d['no_feedback'],z0,320,1968)
        data[(key,'raw_S8')]=(d['raw_z'],z0,320,1968)
        for l in [6,8]:
            z,p0,dofs,pm=data[(key,f'P{l}')]
            a=transformer(p0,z0)
            data[(key,f'C{l}')]=(z-p0+z0,z0,dofs,pm)
            data[(key,f'T{l}')]=(z0+a.T@(z-p0)@a,z0,dofs,pm)
        for (k0,label),(z,e,dof,metal) in data.items():
            if k0!=key: continue
            baseline='S6' if label in ['coarse','fine'] else 'S8'
            zref=data[(key,'S6')][0] if baseline=='S6' else ref
            rows.append(dict(id=key,kind=label,reference=baseline,dof=dof,metal=metal,combined=dof+metal,**compare(name,z,e,zref,z0)))
    table(DATA/(name+'_forward.csv'),rows)
    dump(DATA/(name+'_forward.json'),dict(zero=max(REL(load(OFFLINE/(name+'_'+k+'.npz'))['zero_z'],z0) for k in IDS),
            mutual_db=20*np.log10(np.max(abs(full(z0)-np.diag(np.diag(full(z0)))))),**timer.read()))
if __name__=='__main__': main(sys.argv[1])
