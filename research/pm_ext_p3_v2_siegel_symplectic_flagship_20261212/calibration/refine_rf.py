"""Post-freeze diagnostics. No access to truth or the exact discrete solver."""
from common_rf import *
from bm import solve_bm,grounded_certificate
from solve_rf import fit_arm,recover_columns,snapshot
from time import perf_counter,process_time


def interval_polish(C,s):
    """Steepest contiguous spin reversal, using exact gain on all intervals."""
    n=len(C)
    s=s.copy()
    obj=lambda z:z@(C@z)
    history=[obj(s)]
    threshold=1.e-12*np.sum(abs(C))
    ii,jj=np.triu_indices(n-1)
    lo,hi=ii+1,jj+2
    for _ in range(n):
        W=C*s[:,None]*s
        L=np.diag(W.sum(1))-W
        H=np.zeros((n+1,n+1))
        H[1:,1:]=np.cumsum(np.cumsum(L,axis=0),axis=1)
        gain=-4*(H[hi,hi]-H[lo,hi]-H[hi,lo]+H[lo,lo])
        j=int(np.argmax(gain))
        if gain[j]<=threshold:break
        z=s.copy();z[lo[j]:hi[j]]*=-1
        if obj(z)<=history[-1]+threshold:break
        s=z;history.append(obj(s))
    return s,np.array(history)


def refine():
    out=RUN/'refined'
    out.mkdir(exist_ok=True,parents=True)
    for obs,dut,f in records():
        with np.load(LEGAL/(obs+'.npz')) as z:base=dict(z)
        with (PRED/(obs+'.csv')).open() as fp:
            # Only take each sphere stop code from the frozen logs.
            stops=[(r['r2_stop'],r['r4_stop']) for r in csv.DictReader(fp)]
        rows=[];stored={}
        with np.load(PRED/(obs+'.npz')) as z:
            for idx,(g,m,y,w,target,loads) in enumerate(conditions(base)):
                def fetch(k):return z[str(idx)+'_'+k]
                C=fetch('C')
                start=perf_counter();cpu=process_time()
                rec=dict(observation_id=view(obs,g,m),parent=obs,dut=dut,frequency_ghz=f,graph=g,mult=m,idx=idx)
                a={}
                for name,key in (('bm','s_bm'),('r2','r2_s'),('old','s_old')):
                    s=fetch(key)
                    tick=perf_counter();alt,trace=interval_polish(C,s)
                    rec[name+'_interval_s']=perf_counter()-tick
                    rec[name+'_flips']=len(trace)-1
                    a[name+'_alt']=alt;a[name+'_cost']=trace
                    if name=='bm' and len(trace)>1:
                        Cp,L,t,_=recover_columns(y,w)
                        assert np.array_equal(Cp,C)
                        pred,diag=fit_arm(y,w,target,loads,L,t,alt)
                        snapshot(pred,a,rec,'alt_')
                        snapshot(diag,a,rec,'alt_')
                        snapshot(grounded_certificate(C,alt),a,rec,'alt_')
                for nt,(rank,mode) in enumerate(((2,'random'),(4,'spectral'))):
                    tag='r'+str(rank)+'_'
                    if stops[idx][nt]=='cap':
                        ans=solve_bm(C,rank=rank,start=mode,maxiter=2200,seed=7209+2*dut+nt)
                        old=fetch(tag+'trace')
                        assert np.array_equal(old,ans['trace'][:len(old)])
                        snapshot(ans,a,rec,tag,('dual',))
                        rec[tag+'rerun']=1
                    else:
                        rec[tag+'rerun']=0
                rec.update(elapsed_s=perf_counter()-start,process_s=process_time()-cpu)
                rows.append(rec)
                stored.update({str(idx)+'_'+k:v for k,v in a.items()})
        np.savez_compressed(out/(obs+'.npz'),**stored)
        write(out/(obs+'.csv'),rows)
        print(obs,round(sum(r['elapsed_s'] for r in rows),3),flush=True)

if __name__=='__main__':refine()
