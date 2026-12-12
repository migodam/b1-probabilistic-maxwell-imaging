"""Independent, predeclared sphere and star controls before blind acquisition."""
from common import *
from independent import mie_sphere, matched
from pmchwt import Layers,sphere,harmonic
from fft_vie import Volume


def compare(a,b,z0):
    return dict(train_rel=REL(train(a)-train(z0),train(b)-train(z0)),
                held_rel=REL(held(a)-held(z0),held(b)-held(z0)),
                all_rel=REL(full(a)-full(z0),full(b)-full(z0)))


def main():
    start=Cost()
    rows=[]; pack={}
    eps=3.4-.04j
    m=Metal((14,2))
    info=dict(metal=m.info)
    u,w=sphere(10)
    ell,Y,X,T=harmonic(u,8)
    H=np.concatenate((X,T),axis=1).transpose(1,0,2).reshape(160,-1)
    info['gram']=np.max(abs((H*np.repeat(w,3))@H.T-np.eye(160)))
    obs=u[:20]*.075
    info['conductor_E']=REL(m.fields(obs)[0],rwg.field(m.mesh,K,obs))
    for j,name in [(-1,'sphere'),(3,'star')]:
        p=geometry(j,.075,[.005,-.008,.007])
        if j<0:
            zref=mie_sphere(m,p,eps,L=12,quad=20)
            z8=mie_sphere(m,p,eps,L=8,quad=16)
            info['mie_8_to_12']=compare(z8,zref,m.z0)
        else:
            zref,diag=matched(m,p,eps,14,19)
            z8,diag8=matched(m,p,eps,10,15)
            info['star_check']=dict(**diag,coarse=diag8,change=compare(z8,zref,m.z0))
        pack[name+'_ref']=zref
        for L,QD in [(3,9),(4,11),(5,12),(6,13),(8,16)]:
            clock=Cost()
            layer=Layers(p,L,QD)
            op=layer.couple(p,m)
            z,xi,r=op.solve(eps,details=True)
            a=layer.system(p,eps,False)
            pack[name+str(L)]=z
            record=dict(test=name,kind='PMCHWT',level=L,q=QD,dof=layer.dof,
                        raw_matrix_sym=REL(a,a.T),raw_port_sym=validate(op.solve(eps,sym=False))['reciprocity'],
                        raw_to_sym=compare(op.solve(eps,sym=False),z,m.z0)['all_rel'],
                        zero=la.norm(full(op.solve(1.))-full(m.z0))/la.norm(full(zref)-full(m.z0)),residual=r,
                        **compare(z,zref,m.z0),**validate(z),**clock.read())
            rows.append(record)
            print(name,L,record['train_rel'],record['held_rel'],record['wall_s'],flush=True)
            if j==3 and L==4:
                direct,eq=op.direct(eps)
                info['joint_schur']=dict(rel=REL(direct,engine.network(z,A,TUNE,CFG['off'])[0][0]),residual=eq)
                info['reradiation']=compare(op.solve(eps,feedback=False),z,m.z0)
                ly=Layers(p,L,14,degree=28)
                info['quadrature_plus_series']=compare(ly.couple(p,m).solve(eps),z,m.z0)
        for n in [8,12,16]:
            tick=Cost()
            op=Volume(m,p,n)
            z,x,r=op.solve(eps,details=True)
            pack[name+'fft'+str(n)]=z
            if n==8 and j==-1:
                info['fft_unreduced']=compare(op.direct(eps),z,m.z0)
                info['fft_unpadded']=compare(Volume(m,p,8,crop=False).solve(eps),z,m.z0)
            rows.append(dict(test=name,kind='FFT',level=n,q=1,dof=op.dof,
                             raw_matrix_sym=None,raw_port_sym=validate(z)['reciprocity'],
                             raw_to_sym=None,zero=0.,residual=r,
                             **compare(z,zref,m.z0),**validate(z),**tick.read()))
        table(DATA/'controls.csv',rows)
    np.savez_compressed(DATA/'controls.npz',**pack,z0=m.z0)
    info.update(start.read())
    dump(DATA/'controls.json',info)
    assert info['gram']<1e-11 and info['joint_schur']['rel']<1e-10
    assert all(i['residual']<1e-8 and i['smax']<=1+1e-9 for i in rows)
    assert all(i['train_rel']<.01 for i in rows if i['kind']=='PMCHWT' and i['level']==8)


if __name__=='__main__':
    main()
