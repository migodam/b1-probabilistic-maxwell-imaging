"""Derivative, adjoint, named noise and interface checks. Does not amend frozen predictions."""
from array_paths import *
from array_engine import fit
from prepare_arrays import circuit,NAMES
from _tmtt_intrinsic import Tangent,update,lft,matrix_chart,chart_matrix,J
from numpy.linalg import norm
import parent_rf as rf


def run():
    rng=np.random.default_rng(52018)
    rows=[]
    for n in (2,4,16,64):
        for k in (1,2):
            seed=71000+100*n
            y,M,u=circuit(n,4.e9,k,4,seed)
            true=np.stack([rf.action(M,q) for q in y])
            target=rf.action(M,u)
            held=y[-1]+y[1]
            unknown=rf.action(M,u+held)
            for method in ('native','bm','dp'):
                est=fit(y,true,target,heldloads=held,method=method)
                dy=norm(est['delta_y']-u)/norm(u);dh=norm(est['held_waves'][0]-unknown)/norm(unknown)
                assert max(dy,dh)<1e-7,(n,k,method,dy,dh)
                rows.append(dict(n=n,k=k,check=method,error_y=dy,error_h=dh))
            if n<16:continue
            for mode in ('sp','eu'):
                point=M if mode=='sp' else matrix_chart(M)
                j=Tangent(point,y,mode);g=lambda dims:rng.standard_normal(dims)+1j*rng.standard_normal(dims)
                d=g(j.shape[1]);d=d/norm(d);a=g(j.shape[0])
                p=j.matvec(d);adj=j.rmatvec(a)
                mismatch=abs(np.vdot(a,p)-np.vdot(adj,d))/(norm(a)*norm(p))
                def step(t):
                    q=update(point,j.unpack(t*d),mode)
                    if mode=='eu':q=chart_matrix(q)
                    return lft(q,y)[:,*np.triu_indices(n)].ravel()
                h=2e-5
                fd=norm((step(h)-step(-h))/(2*h)-p)/norm(p)
                assert fd<1.e-7 and mismatch<1.e-11
                rows.append(dict(n=n,k=k,check=mode,adjoint=mismatch,derivative=fd))
    for n in (16,64):
        for dut in range(15):
            seed=71000+100*n+dut
            rng=np.random.default_rng(seed+920000)
            noise={key:rf.sample_sym_noise(n,1.,rng) for key in NAMES}
            for k in (1,2):
                g=f'tma_n{n}_d{dut:02d}_f6_l12_k{k}'
                with np.load(LEGAL/(g+'.npz')) as z:
                    y,M,u=circuit(n,6e9,k,12,seed)
                    sigma=rf.BASE_NOISE/np.sqrt(6/(5+k))
                    e=sigma*np.stack([noise[q] for q in NAMES[:-1] if q!='diag2' or k==2])
                    waves=np.stack([rf.action(M,v) for v in y])+e
                    res=max(norm(waves-z['waves'][0]),norm(y-z['loads'][0]),
                            norm(rf.action(M,u)+sigma*noise['target']-z['target'][0]))
                    assert res<1.e-10
                    rows.append(dict(n=n,k=k,check='parent_rebuild',dut=dut,wave_residual=res))
    write(HERE/'checks.csv',rows)
    print(len(rows),'checks passed')

if __name__=='__main__':run()
