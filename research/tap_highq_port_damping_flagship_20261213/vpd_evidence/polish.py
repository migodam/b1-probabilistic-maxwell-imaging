"""A1 post-exposure sensitivity to 24 extra all-physical updates."""
from basin import *
from field import ROOT
A=ROOT/'vpd_evidence'/'balls'
def main():
    with np.load(A/'packets.npz') as obs:
        model=Resonator(obs['f'])
        y=(obs['S']-ZERO*I)/GAIN
        raw,blank=obs['S'],obs['blank']
    costs={}
    for tag,ix in BANDS.items():
        with np.load(A/(tag+'.npz')) as src:
            names=list(src['names'])
            start=src['trajectory'][[names.index(q) for q in ['LM','VPD12','Fixed12']],-1].reshape(-1,2)
        t0=perf_counter()
        cache=model.solve(start,list(range(3)))
        path,_,t,ok,vals=run(model,y,ix,start,cache,'LM',0.,False)
        # Gradient mapping of half of the squared, normalized objective.
        tx,jx=model.solve(path[-1],ix)
        _,g,_=Target(model.blank[ix],y[ix],0.).eval(tx,jx)
        mapping=np.linalg.norm(path[-1]-np.clip(path[-1]-g,0,12),axis=1)
        np.savez_compressed(A/(tag+'_48.npz'),trajectory=path,accepted=ok,physical=vals,T=t,g=g,pg=mapping)
        costs[tag]=perf_counter()-t0
        print('physical finish',tag,round(costs[tag],3),flush=True)
    rows=[]
    with np.load(A/'packets.npz') as obs:truth=obs['chi']
    for tag,ix in BANDS.items():
        with np.load(A/(tag+'_48.npz')) as r:
            x=r['trajectory'][-1]
            tt=r['T']
            e=(np.linalg.norm(x-truth,axis=-1)/np.linalg.norm(truth))
            w=np.sqrt(fro2(cal(tt)-raw[ix]).sum(-1)/fro2(raw[ix]-blank[ix]).sum())
            for l,name in enumerate(('LM','VPD12','Fixed12')):
                selected=np.arange(l*289,(l+1)*289)
                pass48=(e[selected]<.2)&(w[selected]<.1)
                with np.load(A/(tag+'.npz')) as src:
                    pass24=src['passed'][list(src['names']).index(name)].ravel()
                rows.append(dict(band=tag,method=name,passed=pass48.sum(),recovered=(pass48&~pass24).sum(),
                     lost=(pass24&~pass48).sum(),parameter=np.median(e[selected]),raw=np.median(w[selected]),
                     border=np.sum((x[selected]<=1.e-6).any(-1)),miss_stationary=int(((~pass48)&(r['pg'][selected]<1e-7)).sum()),
                     wall_all=costs[tag]))
    save_csv(A/'polish.csv',rows)
if __name__=='__main__':main()
