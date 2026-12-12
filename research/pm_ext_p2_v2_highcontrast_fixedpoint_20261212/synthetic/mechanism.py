"""Counterfactual one-step tests on fixed, training-derived full-frequency anchors.

This diagnostic has no path back into the reconstructions. It separately disables
the loaded state and the source/recovery map while holding the other map fixed.
"""
from shapes import *
from projected import consensus_qp
import csv

def relative(a,b):
    return float(t.linalg.vector_norm(a-b)/t.linalg.vector_norm(b).clamp_min(1e-20))

def direction(p,state,x,v,kind,gv,mix,tau):
    p.loaded=mix
    p.wave_gram()
    if gv!=mix:
        U=np.linalg.inv(np.eye(16)+p.g.z0)
        BUP=p.g.b.mT@tensor(U,t.complex64)
        p.GvV=p.GvV+(1 if mix else -1)*BUP
    r,J,L=p.tangent(x,state,tau)
    Tx=p.deriv(v) if v is not None else None
    if Tx is not None:
        J=J@Tx
        H=J.mT@J+(Tx.mT@p.P)@Tx
        grad=J.mT@r+Tx.mT@(p.P@x)
        curv=H.diagonal()
        diag=(curv*p.dx**2).clamp_min(.015*t.mean(curv*p.dx**2))/p.dx**2
        H=H.clone()
        H.diagonal().add_(.08*diag+1e-3)
        dv=t.linalg.solve(H,-grad)
        dv=dv/t.maximum((dv/p.dx).abs().amax(),tensor(1.))
        step=p.render((v+dv).clamp(p.lower,p.upper))-x
    else:
        H=J.mT@J+p.P
        grad=J.mT@r+p.P@x
        diag=H.diagonal().clone()
        diag=diag.clamp_min(.15*diag.mean())
        step=consensus_qp(H,grad,x,.08*diag)
    return dict(gradient=grad,step=step)

def replay(g,case,kind):
    start=clock()
    base=SYN/'formal'/'runs'/(case+'_'+kind)
    run=json.loads(base.with_suffix('.json').read_text())
    h=run['history']
    if kind=='Shape-Port':
        pos=min((row['objective'],row['i']) for row in h if row['stage'].startswith('compare_'))[1]
        p=ShapeProblem(g,case,kind)
        tau=2.
    else:
        pos=next(row['i'] for row in h if row['stage']=='f4' and row['kind']=='switch')
        p=Problem(g,case,kind)
        tau=4.
    with np.load(base.with_suffix('.npz')) as f:
        x=tensor(f['trajectory'][pos],t.float32)
        v=tensor(f['params'][pos],t.float32) if 'params' in f else None
    state=g.fields(x,4,force='direct')
    out={}
    for tag,gv,mix,strength in [('raw',0,0,0.),('open',0,0,tau),('source',0,1,tau),('prop',1,0,tau),('loaded',1,1,tau)]:
        out[tag]=direction(p,state,x,v,kind,gv,mix,strength)
    data=dict(target=case,method=kind,index=pos,tau=tau,mu=.08,
              state_error=state.residual,**p.saved['wave_basis'])
    data.pop('scale')
    for name in ('gradient','step'):
        for a,b in [('open','raw'),('source','open'),('prop','open'),('loaded','open'),('loaded','source')]:
            data[f'{name}_{a}_to_{b}']=relative(out[a][name],out[b][name])
    sync()
    data['seconds']=clock()-start
    print(case,kind,pos,'propagation contribution %.4g'%data['step_loaded_to_source'],
          'total %.4g'%data['step_loaded_to_open'],flush=True)
    return data

if __name__=='__main__':
    g=Grid()
    for i in range(4):g.finite_matrix(i)
    with (SYN/'mechanism.csv').open('w',newline='') as f:
        for i,case in enumerate(ALL):
            for kind in ('Port-Wave','Shape-Port'):
                row=replay(g,case,kind)
                if i==0 and kind=='Port-Wave':
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
