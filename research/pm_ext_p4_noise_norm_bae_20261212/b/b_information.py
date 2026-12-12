"""Post hoc data curvature and transfer at frozen 15-call pilots. Does not edit any fit."""
import csv
from pathlib import Path
from b_seal import (OUT, np, prepare_model, packet, read, bridge, inv, upper_jac,
                    real_rows, eta_factor, gamma_jac, whitening, load, local_inverse)
H=Path(__file__).resolve().parent
def calculate():
    assert (OUT/'b_seal.json').exists()
    with np.load(H/'b_arrays.npz') as saved:
        truth=saved['truth']
    _,model=prepare_model()
    p=packet('switch_error_16')
    out=[]
    for i in range(6):
        a,rec=read('switch_error_16',i,'fgls')
        if rec['prefix_fallback']:a,_=read('switch_error_16',i,'fgls',True)
        x=a['warm_x']
        free=(x>1e-6)&(x<4-1e-6)
        v=truth[i].ravel()[free];v=v/np.linalg.norm(v)
        S,dS=inv._scattering(model,x,True)
        np.testing.assert_allclose(S,a['warm_S'],rtol=1e-10,atol=1e-12)
        plane,_=bridge._fit_native_plane(p,i)
        g,active=p['gamma_characterized'][i],p['active']
        q,dq=load(S,active,g,dS)
        J=real_rows(upper_jac(plane.predict(q,dq)[1]))[:,free]
        R=inv._material_problem(model,.12,(0.,4.),.75,.55)[-1][:,free]
        eta,_=eta_factor(p,plane,q)
        gamma=gamma_jac(S,active,g,p['codes'],plane,q)
        s=float(np.hypot(p['target_sigma_real'],p['model_sigma_real']))
        A=J/s
        for arm in ['restart','eta','phase','gamma','fgls','diag']:
            w=whitening(arm,s,eta,gamma)
            G=w(J)
            P=local_inverse(J,w,R)@J
            d=dict(i=i,object_id=str(p['objects'][i]),arm=arm,
                   curvature_ratio=np.sum(G**2)/np.sum(A**2),
                   true_direction_ratio=np.sum((G@v)**2)/np.sum((A@v)**2),
                   effective_df=np.trace(P),true_direction_gain=v@P@v,
                   true_direction_bias=np.linalg.norm(P@v-v))
            if arm=='fgls':
                B=np.c_[eta,gamma]/s
                h=B.T@(A@v)
                d['woodbury_defect']=abs(1-h@np.linalg.solve(np.eye(len(h))+B.T@B,h)/np.sum((A@v)**2)-d['true_direction_ratio'])
                assert d['woodbury_defect']<1.e-9
            out.append(d)
    with (H/'b_information.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(out[0])+['woodbury_defect'],lineterminator='\n')
        w.writeheader();w.writerows(out)
    for u in dict.fromkeys(r['arm'] for r in out):
        print(u,[round(float(np.median([r[k] for r in out if r['arm']==u])),5)
            for k in list(out[0])[3:]])
if __name__=='__main__':calculate()
