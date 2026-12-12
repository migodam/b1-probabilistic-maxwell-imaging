"""Offline scoring for the sealed 16³ wideband reconstructions only."""
import json, csv, argparse
from time import perf_counter,process_time
import numpy as np
from scipy.optimize import nnls
from b_model import RUN,HERE,BASE,FREQ,CASES,contract
from information import columns,SIG0
from score import wave_metrics,upper_triangle,rms,rel_l2
OUT=HERE/'evidence'
METHODS=('const','ind','debye_L2','debye_JTV','multi_JTV')
FIELDS=('eps_inf','delta','sigma')
BANDS=('fixed','two')
def up(x):
    for axis in (-1,-2,-3):x=np.repeat(x,2,axis=axis)
    return x
def read(file):
    with file.open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def lift(eps,kind,check=False):
    """Exact active-set enumeration. Only the first six frequencies enter the map."""
    assert kind in BANDS and eps.shape[0]>=6
    c=columns(FREQ[:6],kind)
    v=(eps[:6]-1.).reshape(6,-1)
    A=np.vstack((c.real,c.imag))
    Y=np.vstack((v.real,v.imag))
    n=A.shape[-1]
    best=np.zeros((n,Y.shape[1]))
    cost=np.sum(Y*Y,axis=0)
    for face in range(1,2**n):
        j=np.flatnonzero((face>>np.arange(n))&1)
        a=A[:,j]
        t=np.linalg.pinv(a)@Y
        pos=(t>=-1e-10).all(0)
        t=np.maximum(0,t)
        loss=np.sum((a@t-Y)**2,axis=0)
        better=pos & (loss<cost)
        if better.any():
            cost[better]=loss[better]
            best[:,better]=0
            best[np.ix_(j,better)]=t[:,better]
    if check:
        for j in np.linspace(0,len(cost)-1,24,dtype=int):
            u,r=nnls(A,Y[:,j])
            np.testing.assert_allclose(best[:,j],u,atol=1.e-7,rtol=1e-8)
            np.testing.assert_allclose(cost[j]**.5,r,atol=1.e-10)
    theta=np.stack((best[0]+1,best[1:-1].sum(0),SIG0*best[-1]))
    curve=1+columns(FREQ,kind)@best
    return theta.reshape(3,*eps.shape[1:]),curve.reshape(7,*eps.shape[1:])

def param_row(case,m,kind,theta,v,cost):
    t,u=v['theta16'],v['theta32']
    mask,roi,pure=v['mask32'],v['roi32'],v['fraction32']==0
    fine=up(theta)
    rows=[]
    for j,name in enumerate(FIELDS):
        b=BASE if j==0 else 0.
        e,ref=fine[j],u[j]
        rows.append(dict(case=case,method=m,model=kind,field=name,
               rel16=rel_l2(theta[j]-b,t[j]-b),rel32=rel_l2(e-b,ref-b),
               rmse16=rms(theta[j]-t[j]),rmse32=rms(e-ref),
               interior=rel_l2(e[mask]-b,ref[mask]-b),bg_rms=rms(e[pure]-b),
               ref_roi=ref[roi].mean(),fit_roi=e[roi].mean(),roi_rmse=rms((e-ref)[roi]),
               ref_peak=np.max(ref),fit_peak=np.max(e),**cost))
    return rows
def material(eps,v):
    t,u=v['eps16'],v['eps32']
    x=up(eps)
    frac=v['fraction32'];mask=v['mask32'];roi=v['roi32'];bg=frac==0
    rel=lambda a,b:rel_l2(a-BASE,b-BASE)
    r=dict(mat16=rel(eps[:6],t[:6]),mat32=rel(x[:6],u[:6]),mat16_h2=rel(eps[6],t[6]),mat32_h2=rel(x[6],u[6]),
           real16=rel(eps[:6].real,t[:6].real),imag16=rel_l2(eps[:6].imag,t[:6].imag),
           interior=rel(x[:6,mask],u[:6,mask]),special=rel(x[:6,roi],u[:6,roi]),
           boundary=rel(x[:6,(frac>0)&(frac<1)],u[:6,(frac>0)&(frac<1)]),
           background_rms=rms(x[:6,bg]-BASE),roi32=int(roi.sum()))
    for threshold in (15,30,45):
        ref=abs(u[2]-BASE)>=threshold*BASE/100
        pred=abs(x[2]-BASE)>=threshold*BASE/100
        r['iou'+str(threshold)]=(pred&ref).sum()/(pred|ref).sum()
        r['vol'+str(threshold)]=pred.sum()/ref.sum()
        if threshold==30:
            cell=(1.25*299792458e3/(3e9*np.sqrt(BASE)*32))**3
            r.update(ref_mm3=ref.sum()*cell,est_mm3=pred.sum()*cell)
    return r
def costs(base,case,m):
    stem=base/'trace'/f'{case}_{m}'
    d=json.loads(stem.with_suffix('.json').read_text())
    rounds=[json.loads(l) for l in stem.with_suffix('.jsonl').read_text().splitlines()]
    assert sum(len(i['frequency_indices']) for i in rounds)==d['attempted_frequency_slots']
    out={k:d[k] for k in ['wall_s','cpu_s','prediction_s','prediction_cpu_s','stop','device','candidates','accepted','failed','projected_fallbacks','attempted_frequency_slots']}
    out.update(wall=d['wall_s']+d['prediction_s'],cpu=d['cpu_s']+d['prediction_cpu_s'],
            last_drop=rounds[-1].get('drop',np.nan),last_lambda=rounds[-1]['lambda_in'],
            last_cost=rounds[-1]['best_cost'],last_accepted=int(rounds[-1]['accepted']),
            max_vie=max(a['max_original_residual'] for r in rounds for a in r['audits']),
            max_s=max(a['main_spectral_norm_s'] for r in rounds for a in r['audits']))
    for k in sorted(set().union(*(v.keys() for v in d['train_ledgers']))):
        out['train_'+k]=sum(v.get(k,0) for v in d['train_ledgers'])
    return out
def freq_metrics(case,m,z,v,sdev):
    eps=z['eps'];r=up(eps);u=v['eps32'];roi=v['roi32'];rows=[]
    for i,f in enumerate(FREQ):
        wi,hi=('coded','h1') if i<6 else ('h2','h12')
        at=lambda a:a[i] if i<6 else a
        y,t=at(z[wi]),at(v[wi+'_clean'])
        p,h=at(z[hi]),at(v[hi+'_clean'])
        a,b=r[i,roi].mean(),u[i,roi].mean()
        rows.append(dict(case=case,method=m,f=f,role='train' if i<6 else 'holdout',
                         mat16=rel_l2(eps[i]-BASE,v['eps16'][i]-BASE),mat32=rel_l2(r[i]-BASE,u[i]-BASE),
                         roi_re=a.real,roi_im=a.imag,truth_re=b.real,truth_im=b.imag,
                         active_clean_sigma=rms(upper_triangle(y-t))/sdev,probe_clean_sigma=rms(p-h)/sdev))
    return rows
def panel_results(wave,params):
    verdict=[]
    for case in CASES:
        ws={r['method']:r for r in wave if r['case']==case}
        for m in METHODS[2:]:
            kind='two' if m=='multi_JTV' else 'fixed'
            subset={(r['method'],r['field']):r['rel16'] for r in params if r['case']==case and r['model']==kind}
            fields={k:subset[m,k] for k in FIELDS}
            for rival in ('const','ind','both'):
                opp=('const','ind') if rival=='both' else (rival,)
                wins={g:int(ws[m][g+'_sigma']<min(ws[o][g+'_sigma'] for o in opp)) for g in ['h1','h2']}
                fw={k:int(fields[k]<min(subset[o,k] for o in opp)) for k in FIELDS}
                verdict.append(dict(case=case,method=m,rival=rival,**wins,**fw,
                       double=int(all(wins.values())),three=int(all(fw.values())),
                       joint=int(all(wins.values()) and all(fw.values())),abs30=int(max(fields.values())<.30),
                       mat16=int(ws[m]['mat16']<min(ws[o]['mat16'] for o in opp))))
    return verdict
def main():
    start,begin=perf_counter(),process_time()
    seal=json.loads((RUN/'sealed.json').read_text())
    expect={f'predictions/{c}_{m}.npz' for c in CASES for m in METHODS}
    assert seal['complete'] and set(seal['files'])==expect and all((RUN/k).exists() for k in expect)
    wave=[];params=[];freq=[];flat=[]
    for case in CASES:
        with np.load(RUN/'vault'/f'{case}.npz') as h:v={k:h[k] for k in h.files}
        with np.load(RUN/'legal'/f'{case}.npz') as h:v.update({k:h[k] for k in h.files})
        sd=float(v['coded_sigma_70'])*np.sqrt(2)
        for m in (*METHODS,'truth_projection'):
            if m!='truth_projection':
                with np.load(RUN/'predictions'/f'{case}_{m}.npz') as h:z={k:h[k] for k in h.files}
                eps=z['eps']
                row=dict(case=case,method=m,**material(eps,v),**costs(RUN,case,m))
                for g in ('h1','h2','h12'):
                    def measure(a):
                        return wave_metrics(g,a,v[g+'_70'],v[g+'_clean'],v[g+'_blank'],float(v[g+'_sigma_70']))
                    row.update(measure(z[g]))
                    if g=='h2' and m=='ind':flat.append(dict(case=case,**measure(z['h2_flat'])))
                row['train_sigma']=rms(upper_triangle(z['coded']-v['coded_70']))/sd
                row['train_clean_sigma']=rms(upper_triangle(z['coded']-v['coded_clean']))/sd
                assert row['h1_count']==1152 and row['h2_count']==240 and row['h12_count']==192
                wave.append(row)
                freq.extend(freq_metrics(case,m,z,v,sd))
            else:eps=v['eps16']
            choices=BANDS if m in ('const','ind','truth_projection') else (('two',) if m=='multi_JTV' else ('fixed',))
            for kind in choices:
                theta,re=lift(eps,kind,check=True)
                if m in METHODS[2:]:
                    np.testing.assert_allclose(re,eps,rtol=1e-7,atol=1e-7)
                    np.testing.assert_allclose(theta,z['theta'],rtol=1e-7,atol=1e-7)
                    theta=z['theta']
                cost=dict(project_six_rmse=rms(re[:6]-eps[:6]),project_out_rmse=rms(re[6]-eps[6]))
                params+=param_row(case,m,kind,theta,v,cost)
    write('b_scores.csv',wave);write('b_parameters.csv',params);write('b_frequency.csv',freq);write('b_flat.csv',flat)
    verdict=panel_results(wave,params)
    write('b_wins.csv',verdict)
    medians=[]
    for label,subset in [('all',CASES),('13ps',CASES[:4]),('variable',CASES[4:]),('debye_var',CASES[4:6]),('cole',CASES[6:])]:
        for m in METHODS:
            r=[q for q in wave if q['case'] in subset and q['method']==m]
            s=[q for q in verdict if q['case'] in subset and q['method']==m and q['rival']=='both']
            keys='train_sigma h1_sigma h2_sigma h12_sigma h12_clean_sigma mat16 mat32 mat32_h2 interior special background_rms vol30 iou30 wall cpu'.split()
            summary={k:np.median([x[k] for x in r]) for k in keys}
            if s:summary.update({'win_'+k:sum(x[k] for x in s) for k in 'h1 h2 double three joint abs30 mat16'.split()})
            for kind in BANDS:
                for field in FIELDS:
                    values=[q['rel16'] for q in params if q['case'] in subset and q['method']==m and q['field']==field and q['model']==kind]
                    if values:summary[kind+'_'+field]=np.median(values)
            medians.append(dict(panel=label,n=len(r),method=m,**summary))
            if label=='all':print(m,[round(summary[k],4) for k in keys[:8]],summary.get('win_joint',''))
    write('b_medians.csv',medians)
    write('b_score_cost.csv',[dict(wall_s=perf_counter()-start,cpu_s=process_time()-begin)])
def selftest():
    r=np.random.default_rng(3528)
    for kind in BANDS:
        q=columns(FREQ,kind)
        y=r.uniform(.05,8,(q.shape[1],64))
        test=1+q@y
        t,fit=lift(test,kind,True)
        np.testing.assert_allclose(fit,test,atol=2e-10)
        np.testing.assert_allclose(t[1],y[1:-1].sum(0),atol=2e-10)
        lift(test+r.standard_normal(test.shape)+1j*r.standard_normal(test.shape),kind,True)
    print('NNLS face and identifiability checks passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    if p.parse_args().test:selftest()
    else:main()
