"""Independent, previously recorded media only. No official observation inputs."""
from solver import *
from choose import grid
def score(u,t):
    a=u>=THRESHOLD;b=t>=THRESHOLD
    return np.linalg.norm(u-t)/np.linalg.norm(t),float(np.sum(a&b)/max(1,np.sum(a|b)))
def run():
    tic,pc=clock(),cpu()
    setup=build()
    print('SETUP',setup,flush=True)
    rows=[];checks=[]
    for i,key in enumerate(DEV_IDS):
        data=read_npz(DEV_DIR/(key+'.npz'))
        args=(data['y'],data['gamma'],data['code'],setup)
        a=Contrast(*args)
        m,p0=a.anchor(0.)
        assert a.stop is None
        W=Whitening(p0['S'],data['code'],data['gamma'])
        check=validate(key,p0['S'],data,W,i)
        checks.append(check)
        save_csv(BASE/'derivative.csv',checks)
        print('TEST',key,check['derivative'],check['mc_relative'],check['rms_prediction'],flush=True)
        for name,(lam,amp) in {'C0':(0.,0.),**grid}.items():
            tt=clock()
            d=Contrast(*args)
            q=d.polish(m,p0,'C0' if name=='C0' else 'B',lam,amp,name!='C0')
            t=clock()
            u=q['u']
            s1,s2,info=bare(u)
            h1=s1[np.ix_([12,13],ACTIVE[4])]
            h2=load(s2,ACTIVE[4],data['g2'])[0]
            charged=a.t_anchor+clock()-tt
            truth=data['x'].ravel()
            e,j=score(u,truth);em,jm=score(m,avg(truth))
            h=rms(h1-data['h1'])/(np.sqrt(2.)*HOLDOUT_SIGMA)
            g=rms(upper(h2-data['h2']))/(np.sqrt(2.)*HOLDOUT_SIGMA)
            kkt=max((r['kkt'] for r in d.qp),default=0.)
            err=max(float(abs(avg(u)-m).max()),0.,float(-np.min(u)),float(np.max(u)-4.))
            moved=float(np.linalg.norm(u-p0['u']))
            valid=bool(np.isfinite([e,j,em,jm,h,g]).all() and kkt<=1e-5 and err<1.e-9 and charged<=210.
                       and (name=='C0' or (moved>1.e-10 and q['sse']<p0['sse'])))
            row=dict(case=key,name=name,penalty=lam,amplitude=amp,charged_s=charged,anchor_s=a.t_anchor,
               detail_s=t-tt,stop=d.stop,valid=valid,kkt=kkt,error=err,moved=moved,fit=q['sse'],
               accepted=sum(int(r['accepted']) for r in d.trace),coarse_l2=em,coarse_iou=jm,fine_l2=e,
               fine_iou=j,h1=h,h2=g,**info)
            rows.append(row)
            save_csv(BASE/'development.csv',rows)
            print('DEVELOPED',key,name,valid,round(charged,3),round(e,5),round(j,5),round(h,5),round(g,5),flush=True)
    write_json(BASE/'development.json',as_json(dict(**setup,nrows=len(rows),epoch_s=epoch(),wall_s=clock()-tic,cpu_s=cpu()-pc)))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
