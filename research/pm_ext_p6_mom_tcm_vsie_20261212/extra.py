"""Post-freeze controls. Calibrating ball is fixed before matching."""
from inversion import *

def add(m,p,a):
    t=np.zeros(12,complex);t[list(p)]=1j*a
    return (m[0]+np.diag(t),*m[1:])
def ball():
    p,h=grid(6); offs=(np.arange(7)-3)/7*h
    vol=sum((la.norm(p+np.array(x),axis=1)<=.075).astype(float) for x in product(offs,repeat=3))
    return 1.5*vol/343
def match():
    t=time.perf_counter();c=time.process_time()
    des=setup()
    rows=[];best=None;total=0
    for name in ('closed','mixed'):
        m=model(name,'ref');zm,ec=material(*m,ball())
        model5=model(name,'main')
        a=des['closed'];tune=a['tune']
        if name=='closed':
            ref=echo(m[0],*oper(a))
            y0=db(rms(upper(network(zm,*oper(a))[0]-network(m[0],*oper(a))[0])))
        for js in product(range(3),repeat=4):
            p=tuple(3*i+j for i,j in enumerate(js))
            for extra in range(-60,61,10):
                z=add(m,p,extra)[0];zt=add((zm,),p,extra)[0]
                for off in range(-100,101,10):
                    total+=1
                    y=echo(z,p,tune,off)
                    if abs(y-ref)>.30:continue
                    s,i=network(z,p,tune,off)
                    delta=db(rms(upper(network(zt,p,tune,off)[0]-s)))
                    r=dict(layout=name,active='-'.join(map(str,p)),d_active=extra,offset=off,echo=y,cal=delta,
                           gap=abs(delta-y0),rank=0,phi=0.)
                    rows.append(r)
                    if name=='closed' and p==tuple(a['active']) and off==extra==0:continue
                    if r['gap']>1. and best is not None and r['gap']>best['gap']:continue
                    v=spectrum(jac(hfields(model5[1],i))); r.update(rank=int(sum(v>=1)),phi=float(np.log1p(v*v).sum()))
                    def score(e):return (-max(e['gap']-1.,0),e['rank'],e['phi'])
                    if best is None or score(r)>score(best):best=r
    table(OUT/'calibration_search.csv',rows)
    dump(OUT/'calibration.json',dict(first=ref,cal=y0,chosen=best,N=total,inside_first=len(rows),
        inside_both=sum(r['gap']<=1 for r in rows),sec=time.perf_counter()-t,cpu=time.process_time()-c,peak_MiB=rss()))
    print((OUT/'calibration.json').read_text())
def eval_cal():
    r=json.loads((OUT/'calibration.json').read_text())['chosen']
    name=r['layout'];p=list(map(int,r['active'].split('-')))
    d=dict(setup()[name],active=p,off=r['offset'])
    m=add(model(name,'ref'),p,r['d_active']);m5=add(model(name,'main'),p,r['d_active'])
    a=np.load(OUT/'parents.npz')
    n1=np.load(OUT/'closed_legal.npz')['y']-np.load(OUT/'closed_score.npz')['target']
    n2=np.load(OUT/'closed_score.npz')['raw']-np.load(OUT/'closed_score.npz')['held']
    blank=upper(network(m[0],*oper(d))[0]);b=hold(m[0],d)
    tr=[];te=[];data=[]
    t=time.perf_counter();t0=time.process_time()
    for x in a['truth']:
        z,e=material(*m,x.ravel())
        s,i=network(z,*oper(d))
        tr.append(upper(s));te.append(hold(z,d))
        data.append(int(sum(spectrum(jac(hfields(e,i)))>=1)))
    np.savez(OUT/'cal_legal.npz',y=np.array(tr)+n1,blank=blank,ids=a['objects'])
    np.savez(OUT/'cal_score.npz',target=tr,held=te,raw=te+n2,held_empty=b)
    y=np.load(OUT/'cal_legal.npz')['y']
    sols=[fit_one(m5,d,v) for v in y]
    np.savez(OUT/'cal_pred.npz',x=[s[0].x for s in sols],pred=[s[1] for s in sols],held=[s[2] for s in sols])
    rows=[]
    for j,(opt,pred,held,sv) in enumerate(sols):
        rows.append(dict(id=j+1,**geometry(opt.x.reshape((5,)*3),a['fine'][j]),power=db(rms(tr[j]-blank)),
                 tr_rms=rms(pred-y[j])/(SIG*np.sqrt(2)),held_rel=rel(held-b,te[j]-b),held_rms=rms(held-te[j]),
                 held_raw=rms(held-te[j]-n2[j])/(SIG*np.sqrt(2)),rank=data[j],nfev=opt.nfev,status=opt.status,peakS=sv))
    table(OUT/'cal_scores.csv',rows)
    dump(OUT/'cal_summary.json',dict(medians={k:float(np.median([v[k] for v in rows])) for k in rows[0]},
                        sec=time.perf_counter()-t,cpu=time.process_time()-t0,peak_MiB=rss()))
    print((OUT/'cal_summary.json').read_text())

def ablate():
    d0=setup()['closed'];d1=setup()['mixed']
    t=time.perf_counter();c=time.process_time()
    rows=[];svs={}
    for r,shift in product([0,1],repeat=2):
        if r==shift:
            z,e,g=model('mixed' if r else 'closed','main')
        else:
            geo=dict(BASE,r=d1['g']['r'] if r else BASE['r'],shift=d1['g']['shift'] if shift else 0.)
            z,e=Chamber(geo,8,14,2).fields(5)
        for a,off in product([0,1],repeat=2):
            label=f'{r}{shift}{a}{off}'
            pp=((d1 if a else d0)['active'],d0['tune'],(d1 if off else d0)['off'])
            s,ii=network(z,*pp)
            h=hfields(e,ii)
            j=jac(h)
            v=spectrum(j);svs[label]=v
            v0=svs['0000']
            if label=='0000':fbase=la.norm(v0)
            rep=spectrum(jac(np.repeat(h[:1],len(h),0)))
            fields=la.svdvals(h.transpose(1,2,0,3).reshape(375,-1))
            rows.append(dict(k=label,echo=echo(z,*pp),**metrics(v),
                       equal_base=int(sum(v*fbase/la.norm(v)>=1)),repeat=int(sum(rep>=1)),
                       f1=fields[0]**2/(fields@fields)))
    table(OUT/'ablate.csv',rows);np.savez(OUT/'ablate.npz',**svs)
    dump(OUT/'ablate_cost.json',dict(sec=time.perf_counter()-t,cpu=time.process_time()-c,peak_MiB=rss()))
    print((OUT/'ablate.csv').read_text())
if __name__=='__main__':
    match();eval_cal();ablate()
