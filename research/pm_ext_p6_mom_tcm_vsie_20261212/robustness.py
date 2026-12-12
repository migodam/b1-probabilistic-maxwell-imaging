"""Sensitivity to the evaluation budget, reference grid, and passive point model."""
from extra import *

def passive(name,d):
    n=5
    mesh,b,_=structure(BASE,ns=14,width=2,kind='single')
    mass=rwg.mass(mesh)
    z=rwg.impedance(mesh,K)+RS*mass
    w=la.solve(z,b[:,0]);w/=b[:,0]@w
    rr=np.vdot(w,(z-RS*mass)@w).real
    length=np.sqrt(6*np.pi*rr/(ETA*K**2))
    _,old=isolated(14,2)
    zz,e,g=point(d['g'],5,14,2)
    diag=np.diag(zz).copy()
    zz*=(length/old)**2;np.fill_diagonal(zz,diag)
    return (zz,e*length/old,g),length
def solve(m,d,y,held,ref,limit):
    t=time.perf_counter();c=time.process_time()
    out=[fit_one(m,d,yi,limit) for yi in y]
    dt=time.perf_counter()-t;dc=time.process_time()-c
    rows=[]
    b=hold(m[0] if d.get('trimmed',False) else model(d['parent'],'ref')[0],d)
    for idx,(opt,pred,he,sv) in enumerate(out):
        rows.append(dict(id=idx+1,**geometry(opt.x.reshape((5,)*3),ref[idx]),held_rel=rel(he-b,held[idx]-b),
                held_abs=rms(he-held[idx]),train=rms(pred-y[idx])/(np.sqrt(2)*SIG),smax=sv,
                nfev=opt.nfev,status=opt.status,optimality=opt.optimality))
    return rows,dict(x=[v[0].x for v in out],pred=[v[1] for v in out],held=[v[2] for v in out]),dt,dc
def main():
    des=setup();r=json.loads((OUT/'calibration.json').read_text())['chosen']
    ref=np.load(OUT/'parents.npz')['fine']
    rows=[];summary=[];check=[]
    def register(name,tag,m,d,y,h,lim):
        a,so,wall,cpu=solve(m,d,y,h,ref,lim)
        rows.extend([dict(arm=name,tag=tag,**v) for v in a])
        np.savez_compressed(OUT/f'robust_{name}_{tag}.npz',**so)
        summary.append(dict(arm=name,tag=tag,**{k:float(np.median([v[k] for v in a])) for k in
                       ['rel','inside','bg_rms','volume','IoU','held_rel','held_abs','train','nfev']},
                       capped=sum(v['status']==0 for v in a),maxS=max(v['smax'] for v in a),
                       wall_s=wall,cpu_s=cpu,peak_MiB=rss()))
        print(summary[-1],flush=True)
        table(OUT/'robust_scores.csv',rows);table(OUT/'robust.csv',summary)
    pcheck=[]
    for name in ('tight','open'):
        d=dict(des[name],parent=name); m0=model(name,'main')
        m,l=passive(name,d)
        legal=np.load(OUT/f'{name}_legal.npz');a=np.load(OUT/f'{name}_score.npz')
        for tag,mm in [('real',m),('real_cal',(m0[0],*m[1:]))]:
            s0=all_s(m0[0],d['tune']);s1=all_s(mm[0],d['tune'])
            ds=[];sc=[];ds0=[];sp=[]
            for x,zt in zip(ref,a['z']):
                z,_=material(*mm,resample(x,5).ravel())
                st=all_s(zt,d['tune']);s=all_s(z,d['tune'])
                sc.append(rel(s,st));ds.append(rel(s-s1,st-s0))
                f=lambda v:upper(network(v,*oper(d))[0])
                ds0.append(rel(f(z)-f(mm[0]),f(zt)-f(m0[0])))
                sp.append(la.svdvals(s)[0])
            pcheck.append(dict(arm=name,tag=tag,ell=l,empty=rel(s1,s0),blank_Smax=la.svdvals(s1)[0],
                            minR=la.eigvalsh(mm[0].real)[0],Smax=max(sp),S=np.median(sc),dS=np.median(ds),loaded_delta=np.median(ds0)))
            register(name,tag,mm,d,legal['y'],a['held'],30)
    table(OUT/'passive.csv',pcheck)
    for base in ('closed','mixed'):
        t=time.perf_counter();c=time.process_time()
        ch=Chamber(des[base]['g'],8,14,2)
        m8=ch.fields(8,True)
        z8=np.array([material(*m8,resample(x,8).ravel())[0] for x in ref])
        cost=dict(build_wall=time.perf_counter()-t,build_cpu=time.process_time()-c,build_MiB=rss())
        for name in ([base,'cal'] if base==r['layout'] else [base]):
            d=dict(des[base],parent=base)
            m5=model(base,'main')
            if name=='cal':
                d.update(active=list(map(int,r['active'].split('-'))),off=r['offset'],trimmed=True)
                m5=add(m5,d['active'],r['d_active'])
                zs=add((z8,),d['active'],r['d_active'])[0]
            else:zs=z8
            legal=np.load(OUT/f'{name}_legal.npz');a=np.load(OUT/f'{name}_score.npz')
            register(name,'long6',m5,d,legal['y'],a['held'],120)
            waves=np.stack([upper(network(z,*oper(d))[0]) for z in zs])
            h=np.stack([hold(z,d) for z in zs])
            y=waves+(legal['y']-a['target'])
            np.savez_compressed(OUT/f'{name}_grid8.npz',y=y,target=waves,held=h,Z=zs)
            register(name,'long8',m5,d,y,h,120)
            check.append(dict(arm=name,**cost,change_train=rel(waves-legal['blank'],a['target']-legal['blank']),
                change_held=rel(h-a['held_empty'],a['held']-a['held_empty']),
                Smax=max(la.svdvals(all_s(q,d['tune']))[0] for q in zs)))
            table(OUT/'refine.csv',check)
if __name__=='__main__':main()
