"""Independent complex-array readout of the calibration endpoints and dual slacks."""
from common import D,O,E,os,np
from pathlib import Path
import mpmath as mp
def precise(a,u):
    with mp.workdps(80):
        def S(z):
            M=mp.matrix(z.tolist());I=mp.eye(z.shape[0])
            return (I-M)*(I+M)**-1
        v=S(u)
        return float(100*mp.norm(S(a)-v)/mp.norm(v))
from collections import defaultdict
import csv
from score import write_csv
from numpy.linalg import norm
def scattering(u):
    I=np.eye(len(u))
    return 2*np.linalg.solve(I+u,I)-I
def main():
    root=Path(os.environ.get('P3_RF_STORE',O/'calibration'))
    rec=defaultdict(list)
    for row in csv.DictReader((D/'calibration/results.csv').open()):
        rec[row['observation_id']].append(row)
    errors=[];unstable=[]
    for name,rows in rec.items():
        gt=np.load(root/'inputs'/(name+'_truth.npz'))
        uu,wh=gt['u'],gt['held']
        gt.close()
        pred=root/'predictions'
        p=np.load(pred/(name+'.npz'))
        direct=pred/('direct_'+name+'.npz')
        q=np.load(direct) if direct.exists() else None
        for row in rows:
            if row['status']!='ok':continue
            key=f"{row['idx']}_{row['method']}_"
            scores=p if not row['repeat_s'] else q
            k=int(row['bin'])
            U,W=(uu,wh) if uu.ndim==2 else (uu[k],wh[k])
            x,y=scores[key+'u'],scores[key+'h']
            if name.startswith('c2_'):
                kappa=np.linalg.cond(np.eye(len(x))+x)
                saved_u=x
                x,U=scattering(x),scattering(U)
            du=100*norm(x-U)/norm(U)
            dw=100*np.max(norm(y-W,axis=(-2,-1))/norm(W,axis=(-2,-1)))
            err=max(abs(du-float(row['parameter_pct']))/max(1.,du),abs(dw-float(row['held_pct']))/max(1.,dw))
            if name.startswith('c2_') and (kappa>1.e8 or err>1.e-7):
                unstable.append(dict(id=name,method=row['method'],idx=row['idx'],graph=row['graph'],
                    noise=row['noise_multiplier'],condition=kappa,reported_pct=row['parameter_pct'],
                    stable_form_pct=du,high_precision_saved_root_pct=precise(saved_u,uu),relative_deviation=err))
                assert abs(dw-float(row['held_pct']))/max(1.,dw)<1e-7
            elif err>1.e-7:raise ArithmeticError((name,key,err))
            if row['method']=='sp_sdp':
                s,C=p[key+'s'],p[key+'C']
                W=C*np.outer(s,s)
                scale=max(abs(C).sum(axis=1).max(),1.e-300)
                L=np.diag(W.sum(axis=1))-W
                ev=np.linalg.eigvalsh(L/scale)
                assert int(row['cert_unique'])==int(ev[0]>=-1.e-9 and ev[1]>1.e-9)
                if row['gap_sufficient']=='1' or row['resistance_sufficient']=='1':
                    assert row['correct_orientation']=='1'
            errors.append((name,err))
        p.close()
        if q is not None:q.close()
    if unstable:write_csv(E/'rf_unstable.csv',unstable)
    print(len(rec),len(errors),len(unstable),max(e[1] for e in errors))
if __name__=='__main__':
    main()
