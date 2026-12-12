"""Known component masks, unknown material constants. A diagnostic at training ports only."""
from b_acquire import A,F,L,H,M
from b_model import *
from b_replay import CPU128
from information import SIG0,columns
from score_b import write
from time import process_time
import json
DEST=HERE/'evidence'
def components(v,case):
    if case[0]=='d':
        spec={'d1':{'L':L,'H':H},'d2':{'M':M,'A':A},'d3':{'F':F,'M':M},'d4':{'F':F}}[case]
        labels=list(spec)
        t=np.array([[x,y,13.,0,z] for x,y,z in spec.values()])
        frac=v['fraction16'];roi=v['roi_fraction16']
        maps=np.array([frac-roi,roi]) if len(t)>1 else np.array([frac])
    else:
        ids=np.flatnonzero(v['weights16'].sum((1,2,3))>0)[1:]
        labels=['BGMFT'[j] for j in ids];maps=v['weights16'][ids];t=v['constituents'][ids]
    z=np.array([cole_cole(t[:,[0,1,4]].T,f,t[:,2]*1e-12,t[:,3]) for f in FREQ])
    check=BASE+np.einsum('fa,axyz->fxyz',z-BASE,maps)
    np.testing.assert_allclose(v['eps16'],check,atol=1e-10)
    return labels,t,maps
def main():
    start,clock=perf_counter(),process_time()
    data={};field=[];cost=[];summary=[]
    for case in CASES:
        with np.load(RUN/'vault'/f'{case}.npz') as h:v=dict(h)
        labels,values,maps=components(v,case)
        sen=np.stack([columns(FREQ[:6],'cole',tau=t,de=de,alpha=a) for x,de,t,a,sig in values])
        data[case]=dict(labels=labels,params=values,maps=maps,sen=sen,rows=[],rhs=[])
    for i,f in enumerate(FREQ[:6]):
        op=CPU128(16,f)
        for case,d in data.items():
            st,ct=perf_counter(),process_time()
            with np.load(RUN/'vault'/f'{case}.npz') as h:
                eps=h['eps16'][i];g=h['real_gamma'][i];wfine=h['coded_clean'][i];old=h['galerkin_s'][i,:16,:16]
            with np.load(RUN/'legal'/f'{case}.npz') as h:sig=float(h['coded_sigma_70'])
            s,j,_,err=op.evaluate(eps/BASE-1,jac=True)
            rel=np.linalg.norm(s[:16,:16]-old)/np.linalg.norm(old)
            assert rel<5.e-6 and err<3e-6
            w,b=contract.coded(s[:16,:16],g,derivative=True)
            mat=j[contract.UPPER]/(BASE*sig)
            col=b@(mat@d['maps'].reshape(-1,16**3).T)
            grad=np.asarray(np.gradient(eps)).reshape(3,-1)
            shift=b@(mat@grad.T)
            cols=(col[:,:,None]*d['sen'][None,:,i]).reshape(len(b),-1)
            d['rows'].append(np.column_stack((cols,shift)))
            d['rhs'].append(contract.take_upper(wfine-w)/sig)
            cost.append(dict(case=case,f=f,wall_s=perf_counter()-st,cpu_s=process_time()-ct,
                      c128_residual=err,port_rel=rel))
        print(f,round(perf_counter()-start,2),flush=True)
    for case,d in data.items():
        A=np.vstack(d['rows']);G=np.vstack((A.real,A.imag))
        diff=np.concatenate(d['rhs']);delta=np.r_[diff.real,diff.imag]
        V=d['params'][:,[0,1,4,2,3]]
        labs=d['labels']
        np.savez_compressed(DEST/('region_'+case+'.npz'),G=G,delta=delta,params=V,labels=labs)
        for mode in (('fixed','free_tau','free_cole') if case in ('u3','u4') else ('fixed','free_tau')):
            keep=np.zeros_like(V,dtype=bool);keep[:,:3]=True
            if mode!='fixed':keep[:,3]=V[:,1]>0
            if mode=='free_cole':keep[:,4]=V[:,1]>0
            for shift in (0,1):
                design=G[:,np.r_[keep.ravel(),[bool(shift)]*3]]
                u,r,vh=np.linalg.svd(design,full_matrices=False)
                rank=(r>1e-10*r[0]).sum()
                assert rank==len(r)
                inv=(vh.T/r)@u.T
                sd=np.linalg.norm(inv,axis=1)
                offset=inv@delta
                part=np.linalg.norm(design@offset)/np.linalg.norm(delta)
                common=dict(case=case,mode=mode,shift=shift,rank=rank,kappa=(r[0]/r[-1])**2,grid_projected=part)
                summary.append(common)
                for k,(j,t) in enumerate(zip(*np.nonzero(keep))):
                    scale=SIG0 if t==2 else 1.
                    value=V[j,t]
                    if t==3:value=np.log(value)
                    field.append(dict(**common,tissue=labs[j],field=['eps_inf','delta','sigma','log_tau_ps','alpha'][t],
                         truth=value,volume16=d['maps'][j].sum(),std=sd[k]*scale,grid_bias=offset[k]*scale,
                         grid_bias_sigma=offset[k]/sd[k]))
    write('region_summary.csv',summary);write('region_crb.csv',field);write('region_cost.csv',cost)
    contract.write_json(DEST/'region_run.json',dict(wall_s=perf_counter()-start,cpu_s=process_time()-clock))
    print('done',perf_counter()-start)
if __name__=='__main__':main()
