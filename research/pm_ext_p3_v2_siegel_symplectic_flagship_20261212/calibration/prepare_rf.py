"""Offline extraction from P3's published N64 scans, plus matched bridge interventions."""
from common_rf import *
from intrinsic import lft
from numpy.linalg import norm

def build():
    src=Path(os.environ.get('P3_RF_STORE',ROOT/'.artifacts/pm_ext_p3_manifold_riemannian_20261212/calibration'))
    oldsrc=src/'inputs'
    truth=RUN/'truth'
    for d in [truth,LEGAL]: d.mkdir(exist_ok=True,parents=True)
    rows=[]
    oldresults=Path(os.environ.get('P3_RF_CSV',ROOT/'research/pm_ext_p3_manifold_riemannian_20261212/calibration/results.csv'))
    with oldresults.open() as fp:
        parent=[row for row in csv.DictReader(fp) if row['family']=='array64' and row['method']=='sp_sdp']
    for obs,dut,f in records():
        with np.load(oldsrc/(obs+'.npz')) as fp: z=dict(fp)
        with np.load(oldsrc/(obs+'_truth.npz')) as fp: gt=dict(fp)
        M=gt['frame']; u=gt['u']; Y=z['y']; raw=z['raw']; eps=z['eps']
        assert norm(raw[:-1]-eps[:-1]-lft(M,Y))<1.e-9
        assert norm(raw[-1]-eps[-1]-lft(M,u))<1.e-9
        B=Y[-1].copy()
        bridges=[B.copy()]; waves=[raw[-2]]
        for k,(i,j) in zip(('path','split'),((0,1),(32,33))):
            B[i,j]=B[j,i]=0.
            wb=lft(M,B)+eps[-2]
            if k in z:
                assert norm(z[k][0]-B)<1.e-12 and norm(z[k][1]-wb)<1.e-9
                wb=z[k][1]
            bridges.append(B.copy());waves.append(wb)
        E=np.eye(64)
        T=E-np.roll(E,2,axis=1)
        extra=50/(100.8+2j*np.pi*f*1.e9*2.67e-9)
        B=B+extra*(T.T@T)
        bridges.append(B.copy()); waves.append(lft(M,B)+eps[-2])
        base=np.stack([raw+(m-1)*eps for m in MULTIPLIERS])
        bridge_w=np.stack([np.stack(waves)+(m-1)*eps[-2] for m in MULTIPLIERS])
        h=z['h']; v=E[0]-E[1]
        h2=h+(.16-.04j)*np.outer(v,v)
        model=np.stack((h,h2))
        w0=lft(M,u+model)
        assert norm(w0[0]-gt['held'])<1e-10
        legal=dict(base_y=Y[:-1],base_w=base[:,:-2],target=base[:,-1],
                   bridge_y=np.stack(bridges),bridge_w=bridge_w,loads=model)
        np.savez_compressed(LEGAL/(obs+'.npz'),**legal)
        # Preserve the original phase convention and per-scan paired noise.
        np.savez_compressed(truth/(obs+'.npz'),frame=M,u=u,held=w0,eps=eps)
        for g,m,y,w,t,loads in conditions(legal):
            note=f'母阵列 {obs}，{g}，原噪声乘 {m}。四频、故障与算法配对。'
            rows.append(dict(dataset='pm_p3v2_rf64_20261212',object_id=f'array64_dut{dut}',
                        observation_id=view(obs,g,m),version='wide_2_finite_characterized',
                        path='legal/'+obs+'.npz',parent_or_note=note))
    write(HERE/'OBSERVATIONS.csv',rows)
    write(truth/'p3_prior.csv',parent)
    print(len(rows),'paired conditions over 15 simulated arrays')

if __name__=='__main__':build()
