"""Post-seal double-precision PEC cross-check. Does not need truth, scores or H1/H2 measurements."""
from common import *
from design import HOLDOUT_SIGMA

def run():
    start,c0=clock(),cpu()
    assert read_json(OUT/'seal.json')['prediction_seal']
    with np.load(OUT/'predictions.npz',allow_pickle=False) as f:
        u,h1,h2,g=(f[k] for k in ('u','h1','h2','gamma'))
        assert tuple(f['arms'])==ARMS
    act=ACTIVE[4];scale=2.**.5*HOLDOUT_SIGMA
    m1=model(12,'h1');m2=model(12,'h2')
    print('setup',clock()-start,flush=True)
    rows=[];a=np.zeros_like(h1);b=np.zeros_like(h2);d=np.zeros_like(h2[:,:,0])
    for i,obj in enumerate(IDS):
        for j,arm in enumerate(ARMS):
            t=clock()
            z,_=m1.loaded_volume(u[i,j],np.r_[act,12,13],1.,audit=True)
            a[i,j]=z_to_s(z)[0][-2:,:4]
            err1=m1.last_audit['relative_state_residual']
            z,_=m2.forward(u[i,j],audit=True)
            b[i,j]=load(z_to_s(z)[0],act,g)[0]
            err2=m2.last_audit['relative_state_residual']
            z,_=m2.loaded_volume(u[i,j],act,(1+g[0])/(1-g[0]),audit=True)
            d[i,j]=z_to_s(z)[0]
            err3=m2.last_audit['relative_state_residual']
            r=dict(object_id=obj,arm=arm,h1_coupled=rms(a[i,j]-h1[i,j])/scale,
                h2_all=rms(upper(b[i,j]-h2[i,j]))/scale,h2_coupled_0=rms(upper(d[i,j]-h2[i,j,0]))/scale,
                h1_state=err1,h2_state=err2,h2_coupled_state=err3,elapsed=clock()-t)
            rows.append(r)
            print(obj,arm,*(round(float(v),12) for v in list(r.values())[2:5]),flush=True)
    save_npz(OUT/'double.npz',dict(h1=a,h2=b,h2_code0=d))
    save_csv(HERE/'precision.csv',rows)
    report=dict(at_epoch_s=epoch(),wall_s=clock()-start,cpu_s=cpu()-c0,maxima={k:max(x[k] for x in rows) for k in
            ('h1_coupled','h2_all','h2_coupled_0','h1_state','h2_state','h2_coupled_state')})
    write_json(HERE/'precision.json',as_json(report));print(report)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
