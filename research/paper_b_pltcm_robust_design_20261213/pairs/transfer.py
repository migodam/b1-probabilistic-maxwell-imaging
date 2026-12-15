"""Move each witness to each physical device, then optimize the load-only Gaussian experiment."""
from search import *
def witnesses():
    ends=np.load(D/'endpoints.npz')
    cases=[('odd',0,'fixed',ODD)]
    for dim in (8,64):
        for arm in ARMS:
            ii=np.flatnonzero((ends['arm']==arm)&(ends['dim']==dim))
            assert len(ii)==4
            k=ii[np.argmin(ends['d'][ii])]
            cases.append((arm,dim,str(ends['start'][k]),ends['u'][k]))
    return cases
def max_codes(zp,zm,dz,f):
    l,ix=h.states(f,h.CODES)
    sp,ip=h.drive(zp,l,ix)
    sm,im=h.drive(zm,l,ix)
    ds=h.upper(.5*im.transpose(0,2,1)@dz@ip)
    vals=np.sum(abs(ds)**2,1)/h.SIG**2
    close=np.max(la.norm(ds-h.upper(sp-sm),axis=1))/h.SIG
    j=int(np.argmax(vals))
    return j,vals[j],close
def evaluate(arm,n,models,source,dim,key,u):
    xp,xm=(extend(CENTER+sign*(R/2)*u,n) for sign in (+1,-1))
    assert min(xp.min(),xm.min())>=-1e-10 and max(xp.max(),xm.max())<4+1e-10
    target=la.norm(xp-xm)/n**1.5
    assert abs(target-DELTA)<1.e-10
    rec=dict(source=source,dim=dim,start=key,receiver=arm,n=n)
    ys=[];au=[];maxima=[];zsets=[]
    for f,m in zip(h.FS,models):
        c=cfg(arm,f)
        v,_,audit,sp,sm,zp,zm,dz=secant(c,m,xp,xm,False)
        ys.append(np.stack([sp,sm,v.reshape(sp.shape)]))
        au.append(audit);zsets.append(np.stack([zp,zm,dz]))
        if source==arm or source=='odd':
            j,p,disc=max_codes(zp,zm,dz,f)
            maxima.append(dict(**rec,GHz=f,id=j,code=''.join(map(str,h.CODES[j])),unit_squared=p,max_subtraction_sigma=disc))
    vals=np.stack(ys)
    dist=la.norm(vals[:,2]);a=np.max(au,axis=0)
    assert max(a[[0,2,3]])<1.e-9 and a[1]<1.e-7
    rec.update(rms=target,d_plan=dist,correct=ndtr(dist*.5),res=a[0],secant_minus_direct=a[1],zsym=max(a[2:]))
    if maxima:
        dstar=np.sqrt(20*sum(x['unit_squared'] for x in maxima))
        assert dstar+1e-8>=dist
        rec.update(d_oracle=dstar,correct_oracle=ndtr(dstar*.5))
    else:rec.update(d_oracle='',correct_oracle='')
    return rec,maxima,vals,np.stack(zsets)
def main():
    t=d.clock()
    cases=witnesses()
    rows=[];oracle=[];waves=[];openz=[];cost=[];idx=[]
    for n in (8,16):
        for arm in ARMS:
            stamp=d.clock()
            ms=[load(SPEC['mapping'][arm][0],f,n) for f in h.FS]
            for j,case in enumerate(cases):
                rec,maxima,vals,z=evaluate(arm,n,ms,*case)
                if maxima:print(arm,n,case[:2],rec['d_plan'],rec['d_oracle'],flush=True)
                rec.update(pair_id=j,row_id=len(rows))
                rows.append(rec);oracle+=maxima;waves.append(vals);openz.append(z)
            del ms
            cost.append(dict(n=n,arm=arm,**d.runtime(stamp)))
    d.table(D/'cross.csv',rows);d.table(D/'oracle.csv',oracle)
    d.table(D/'transfer_cost.csv',cost)
    np.savez_compressed(D/'cross.npz',wave=np.stack(waves),Z=np.stack(openz),u=np.stack([w[-1] for w in cases]))
    d.dump(D/'transfer_total.json',d.runtime(t))
if __name__=='__main__':main()

