"""Only independent procedural media. No official legal or held measurements needed."""
from response import *

def material(u,t):
    a=u>=THRESHOLD;b=t>=THRESHOLD
    return float(np.linalg.norm(u-t)/np.linalg.norm(t)),float(np.sum(a&b)/max(1,np.sum(a|b)))

def run():
    start,pc=clock(),cpu()
    setup=build()
    print('SETUP',setup,flush=True)
    rows=[]
    for key in DEV_IDS:
        sample=read_npz(DEV_DIR/(key+'.npz'))
        a=Response(sample['y'],sample['gamma'],setup)
        m,p0=a.anchor(0.)
        assert a.stop is None
        print('ANCHOR',key,a.t_anchor,p0['sse'],flush=True)
        for name in ('C0',*PRESET):
            tau,theta=PRESET.get(name,(None,1.))
            start_b=clock()
            d=Response(sample['y'],sample['gamma'],setup)
            p=d.polish(m,p0,name if name in ('C0','F') else 'B',tau,theta)
            u=p['u']
            fit_s=clock()-start_b
            s1,s2,k=bare(u)
            h1=s1[np.ix_([12,13],ACTIVE[4])]
            h2=load(s2,ACTIVE[4],sample['g2'])[0]
            charged=a.t_anchor+clock()-start_b
            t=sample['x'].ravel()
            e,i=material(u,t)
            em,im=material(d.mean,avg(t))
            h=float(rms(h1-sample['h1'])/(np.sqrt(2.)*HOLDOUT_SIGMA))
            g=float(rms(upper(h2-sample['h2']))/(np.sqrt(2.)*HOLDOUT_SIGMA))
            delta=float(np.linalg.norm(u-p0['u']))
            rr=float(np.linalg.norm(d.mean-m))
            q=max((k['kkt'] for k in d.qp),default=0.)
            v=violation(u,m)
            acc=sum(x['accepted'] for x in d.trace)
            valid=bool(np.isfinite([e,i,em,im,h,g]).all() and q<1e-5 and v<1e-9 and charged<=210. and
                       (name=='C0' or (delta>1e-10 and p['sse']<p0['sse'])))
            row=dict(case=key,name=name,tau='fixed' if tau is None else tau,theta=theta,
                    charged_s=charged,anchor_s=a.t_anchor,fit_s=fit_s,stop=d.stop,valid=valid,kkt=q,error=v,
                    moved=delta,response=rr,accepted=acc,fit=p['sse'],coarse_l2=em,coarse_iou=im,
                    fine_l2=e,fine_iou=i,h1=h,h2=g,**k)
            rows.append(row)
            save_csv(BASE/'development.csv',rows)
            print('DEVELOPED',key,name,valid,round(charged,2),round(e,5),round(i,5),round(h,5),round(g,5),flush=True)
    write_json(BASE/'development.json',dict(**setup,nrows=len(rows),elapsed_s=clock()-start,cpu=cpu()-pc,epoch_s=epoch()))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
