"""Independent device-only comparison. No training observations or material labels."""
from structured import *
def run():
    rng=np.random.default_rng(2612129208)
    q=np.repeat(np.arange(3)[:,None],8,axis=1)
    rows=[]
    for k in range(256):
        t=rng.uniform(.995,1.005,(8,3,3))
        true=np.stack([loads(q,f,t).T for f in FREQ])
        tau=rng.uniform(-PHI,PHI,8)
        shared=true*np.exp(1j*FREQ[:,None,None]*tau[None,:,None])*(1+rng.uniform(-AMP,AMP,(1,8,3)))
        free=true*np.exp(1j*rng.uniform(-PHI,PHI,true.shape))*(1+rng.uniform(-AMP,AMP,true.shape))
        for scene,g in zip(('legacy','shared','exact'),(free,shared,true)):
            for F in [1,3]:
                log=lambda x:np.log(x/true[:F])
                fit=infer(g[:F])
                err=lambda x:np.rad2deg(np.sqrt(np.mean(log(x).imag**2)))
                rows.append(dict(k=k,scene=scene,nfreq=F,branch=fit['branch'],raw_deg=err(g[:F]),
                       nominal_deg=err(fit['nominal']),estimate_deg=err(fit['estimate']),
                       logamp_rms=np.sqrt(np.mean(log(fit['estimate']).real**2)),
                       tau_deg=np.rad2deg(np.sqrt(np.mean((fit['tau']-tau)**2))) if scene=='shared' else None))
    summary=[]
    for scene in SCENES:
        for F in [1,3]:
            block=[r for r in rows if r['scene']==scene and r['nfreq']==F]
            expected={'legacy':'free','shared':'common','exact':'none'}[scene]
            r=dict(scene=scene,nfreq=F,n=len(block),routing_correct=sum(r['branch']==expected for r in block))
            for key in ['raw_deg','nominal_deg','estimate_deg','logamp_rms','tau_deg']:
                if block[0][key] is not None:r[key]=np.median([x[key] for x in block])
            summary.append(r);print(r)
    write_csv(OUT/'b_dev_device.csv',summary)
if __name__=='__main__':run()
