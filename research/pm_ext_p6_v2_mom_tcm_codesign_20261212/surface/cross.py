"""Fixed-truth crossed conductor and dielectric audits. Run only after sealing."""
from common import *
from pmchwt import Layers
from independent import matched
from fft_vie import Volume
from score import sealed


def compare(z,z0,ref,ref0):
    """Each Δ subtracts its own empty. Also calibrate background as an oracle."""
    adjusted=z-z0+ref0
    return dict(train_rel=REL(train(z)-train(z0),train(ref)-train(ref0)),
                held_rel=REL(held(z)-held(z0),held(ref)-held(ref0)),
                all_rel=REL(full(z)-full(z0),full(ref)-full(ref0)),
                total_rel=REL(full(z),full(ref)),
                calibrated_train=REL(train(adjusted)-train(ref0),train(ref)-train(ref0)),
                calibrated_held=REL(held(adjusted)-held(ref0),held(ref)-held(ref0)),
                calibrated_all=REL(full(adjusted)-full(ref0),full(ref)-full(ref0)))


def main():
    t=Cost()
    bank=sealed()
    m=Metal((14,2))
    coarse=Metal((10,1))
    fine=Metal((18,3))
    rows=[]; independent=[]; qual=[]
    arrays=dict(z0=m.z0,z0_lo=coarse.z0,z0_hi=fine.z0)
    for i,name in enumerate(IDS):
        d=load(OFFLINE/(name+'.npz'))
        p,eps,ref=d['p'],d['eps'].item(),d['z']
        def add(kind,z,err,dof,stamp,metal=m,zref=ref,**extra):
            arrays[name+'_'+kind]=z
            rows.append(dict(id=name,kind=kind,metal=metal.count,dof=dof,combined=dof+metal.count,
                             raw_sym=extra.get('raw_sym',None),residual=err,**compare(z,metal.z0,zref,m.z0),
                             **validate(z),**stamp.read()))
        t1=Cost()
        zalt,diag=matched(m,p,eps,14,19)
        add('wave14',zalt,diag['eq'],diag['cols'],t1)
        qual.append(dict(id=name,residual=d['residual'],raw_matrix=d['raw_matrix_sym'],
                         raw_port=validate(d['raw_z'])['reciprocity'],**validate(ref),
                         raw_rel=compare(d['raw_z'],m.z0,ref,m.z0)['all_rel'],
                         zero_rel=la.norm(full(d['zero_z'])-full(m.z0))/la.norm(full(ref)-full(m.z0)),
                         nofeedback_rel=compare(d['no_feedback'],m.z0,ref,m.z0)['all_rel'],
                         alt_eq=diag['eq'],alt_rank=diag['rank'],alt_cols=diag['cols']))
        for arm,z in bank.items():
            independent.append(dict(id=name,arm=arm,**compare(z['z'][i],m.z0,zalt,m.z0)))
        for L,q in ([(4,11),(6,13)]+([(9,17)] if i==0 else [])):
            tick=Cost()
            lay=Layers(p,L,q)
            s=lay.couple(p,m)
            z,xi,err=s.solve(eps,details=True)
            a=lay.system(p,eps,False)
            add(f'S{L}',z,err,lay.dof,tick,raw_sym=REL(a,a.T))
            if L==6:
                for metal,label in [(coarse,'metal10x1'),(fine,'metal18x3')]:
                    tick=Cost()
                    zs,_,rs=lay.couple(p,metal).solve(eps,details=True)
                    add(label,zs,rs,lay.dof,tick,metal=metal,zref=z)
            del s,lay
        for n,sub in ([(12,1),(16,1),(16,4)] + ([(20,1)] if i==0 else [])):
            tick=Cost()
            v=Volume(m,p,n,sub=sub)
            z,j,err=v.solve(eps,details=True)
            add(f'V{n}'+('_fraction' if sub>1 else ''),z,err,v.dof,tick)
            assert err<1e-7
            del v
        np.savez_compressed(DATA/'cross.npz',**arrays)
        table(DATA/'cross.csv',rows)
        table(DATA/'independent.csv',independent)
        table(DATA/'quality.csv',qual)
        print(name,t.read(),flush=True)
    dump(DATA/'cross_cost.json',dict(metal=[v.info for v in [coarse,m,fine]],**t.read()))


if __name__=='__main__': main()
