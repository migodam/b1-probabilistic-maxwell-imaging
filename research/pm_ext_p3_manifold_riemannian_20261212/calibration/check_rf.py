"""Reproducible, label-independent differential checks. Archived residual audit is offline."""
from solve_rf import INPUT,HERE,write
import native_baseline as native
from geometry import *
import csv
import json
from scipy.linalg import expm
from time import perf_counter


def check():
    rng=np.random.default_rng(182)
    rows=[]
    for start in ('c2_dut1_f1_', 'array_n64_f0.425_dut00','pmhw09_n4_dut1__RII'):
        path=next(x for x in INPUT.glob(start+'*.npz') if not x.stem.endswith('_truth'))
        with np.load(path) as d:
            y=d['y'];w=d['raw']-d['eps']
        if y.ndim==4:y=y[0];w=w[0]
        n=len(y[0])
        seed,report,_=initialize(y,w[:-1])
        p=chart_matrix(seed)
        if start.startswith('pmhw09'):
            p=gn(y,w[:-1],seed,'sp')[0]
            seed=matrix_chart(p)
        assert norm(lft(p,y)-w[:-1])<1e-9
        for mode in ('sp','eu'):
            t=perf_counter();point=p if mode=='sp' else seed
            op=Tangent(point,y,mode)
            v,x=[rng.normal(size=m)+1j*rng.normal(size=m) for m in op.shape]
            x/=norm(x); H=op.unpack(x)
            def f(h):
                obj=update(point,H*h,mode)
                values=lft(obj,y) if mode=='sp' else obj.apply(y)
                return values[:,op.u,op.v].ravel()
            h=2.e-5
            r=op.matvec(x)
            fd=norm((f(h)-f(-h))/(2*h)-r)/norm(r)
            adj=abs(np.vdot(v,r)-np.vdot(op.rmatvec(v),x))/(norm(v)*norm(r))
            assert fd<1e-7 and adj<1e-11
            row=dict(input=path.name,n=n,mode=mode,fd=fd,adjoint=adj,
                     noiseless_rel=norm(lft(p,y)-w[:-1])/norm(w[:-1]))
            if mode=='sp':
                J0=J(n)
                N=update(p,.1*H,mode)
                row.update(defect=norm(N.T@J0@N+2*J0)/(2*norm(J0)),
                           exp_defect=norm(expm(-J0@H).T@J0@expm(-J0@H)-J0)/norm(J0))
                assert row['defect']<1e-10
            if n<=4:
                row['dense_vs_jvp']=norm(op.dense()@x-r)/norm(r)
                assert row['dense_vs_jvp']<1e-10
            row['seconds']=perf_counter()-t
            rows.append(row)
    write(rows,HERE/'checks.csv')
    # Frustrated K3. Any cut has s^T C s = 2, SDP = 3 at the Gram of 120-degree vectors.
    C=np.eye(3)-np.ones((3,3))
    s,diag=synchronize(C)
    assert not diag['cert_psd'] and abs(diag['sdp_relax_minus_round_est']-1)<1e-6
    (HERE/'frustrated_triangle.json').write_text(json.dumps(diag,indent=2)+'\n')
    print('passed',len(rows),'differential checks and K3 SDP non-tightness')


if __name__=='__main__':check()
