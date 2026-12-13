"""On true geometry, independently vary antenna model, volume mesh, surface order and metal mesh.
This secondary diagnostic never changes the inverse fit."""
from common import *
from pmchwt import Layers
from independent import matched
from fft_vie import Volume
from point import Point

def run(name,group):
    timer=Cost()
    metal=Point(name) if group in ['point','point8'] else Metal(name,group if group in ['fine','coarse'] else 'main')
    rows=[]
    arrays=dict(z0=metal.z0)
    for i,key in enumerate(IDS):
        d=load(OFFLINE/(name+'_'+key+'.npz'))
        p,eps=d['p'],d['eps'].item()
        def add(label,z,res,dof,stamp,order=0,rank=0,weight=0):
            arrays[key+'_'+label]=z
            rows.append(dict(id=key,kind=label,metal=metal.count,dof=dof,combined=dof+metal.count,
                residual=res,order=order,rank=rank,weight=weight,**validate(z),**stamp.read()))
        if group=='wave':
            t=Cost()
            za,diag=matched(metal,p,eps,14,19)
            add('wave14',za,diag['eq'],diag['cols'],t,rank=diag['rank'])
        if group in ['series','point','point8','fine','coarse']:
            for l,q in ([(4,11),(6,13)] if group=='series' else [(8,16)] if group=='point8' else [(6,13)]):
                tick=Cost()
                lay=Layers(p,l,q)
                op=lay.couple(p,metal)
                z,xi,err=op.solve(eps,details=True)
                label=dict(point='P6',point8='P8',fine='fine',coarse='coarse').get(group,'S'+str(l))
                add(label,z,err,lay.dof,tick)
                assert err<1e-7
                del xi,lay,op
        if group in ['volume','fraction']:
            for n,sub in ([(12,1),(16,1)] if group=='volume' else [(16,4)]):
                tick=Cost()
                v=Volume(metal,p,n,sub=sub,max_order=96,blocked=name!="S1")
                z,xi,err=v.solve(eps,details=True)
                add(f'V{n}'+('_fill' if sub>1 else ''),z,err,v.dof,tick,order=v.order,weight=v.evaluations)
                del xi,v
                assert err<1e-7
        prefix=DATA/(name+'_cross_'+group)
        np.savez_compressed(prefix.with_suffix('.npz'),**arrays)
        table(prefix.with_suffix('.csv'),rows)
        print(name,key,group,rows[-1],flush=True)
    dump(prefix.with_suffix('.json'),dict(metal=metal.info,**timer.read()))

if __name__=='__main__':run(sys.argv[1],sys.argv[2])
