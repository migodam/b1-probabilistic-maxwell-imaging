"""Scoring and mechanism analysis only. No online import."""
from stage import *
import csv,time,math
from contract import coded,held_probe_response,write_json,write_npz
from score import material_metrics,material_reference,wave_metrics,upper_triangle
from scipy.stats import binomtest
RESULTS=HERE/'results'
def read(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def csvout(name,rows):
    RESULTS.mkdir(parents=True,exist_ok=True)
    with (RESULTS/(name+'.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def group(rows,keys,metrics):
    sets={}
    for row in rows:
        k=tuple(row[s] for s in keys);sets.setdefault(k,[]).append(row)
    return [dict(**dict(zip(keys,k)),count=len(block),**{m:np.median([float(r[m]) for r in block]) for m in metrics}) for k,block in sets.items()]
def raw(n,t,v):
    key=f'n{n}_{TARGETS.index(t)}_{v}';file=data(n)/'predictions'/f'{t}_70_{METHOD[v]}.npz'
    with np.load(file) as p:
        out={'x':{k:p[k][-1] for k in ('x','h1','h2')}}
    for tag in ('BAE','scalar'):
        with np.load(T/'a'/f'n{n}_{t}_{v}_{tag}.npz') as p:
            out[tag]={k:p[k] for k in ('x','h1','h2')}
    return key,out
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def vault(n,t):
    return arrays(data(n)/'vault'/f'{t}.npz')
def material(x,ref):
    fine=ref['x_fine'];pr=ref['x_projected']
    return material_metrics(x,pr,fine,material_reference(pr,fine))
def wave(h,p,ref):
    return wave_metrics(h,p,ref[h+'_70'],ref[h+'_clean'],ref[h+'_blank'],float(ref[h+'_sigma_70']))
def held(h1,h2,ref):return {**wave('h1',h1,ref),**wave('h2',h2,ref)}
def sq(e):return float(np.linalg.norm(e)**2/e.size)
def unit(h,w,ref):
    return (upper_triangle(w) if h=='h2' else w)/(np.sqrt(2)*float(ref[h+'_sigma_70']))
def seal(paths,tag,arrays_required,defects=()):
    for path in paths:
        with np.load(path,allow_pickle=False) as p:
            for key in arrays_required:
                assert key in p and np.isfinite(p[key]).all(),(path,key)
            for key in defects:assert p[key][3]<1.e-5
    write_json(OUT/(tag+'_seal.json'),dict(count=len(paths),files=[p.relative_to(OUT).as_posix() for p in paths]))
def pilot():
    ns=(12,16);names=[key for n in ns for key in keys(n)]
    seal([OUT/'spectra'/(k+'.npz') for k in names],'spectra',['s','axis','parts','dh1','dh2','conditional_vr'])
    seal([OUT/'a1'/(k+'.npz') for k in names],'a1',[m+'_'+h for m in ('x','scalar','BAE') for h in ('S','h1','h2')],[m+'_cost' for m in ('x','scalar','BAE')])
    rrows=[];prows=[];trows=[];srows=[];cross=[]
    for n in ns:
        for v in METHOD:
            for j,t in enumerate(TARGETS):
                key,p=raw(n,t,v);ref=vault(n,t)
                s=arrays(OUT/'spectra'/(key+'.npz'))
                f=arrays(OUT/'a1'/(key+'.npz'))
                sub=dict(n=n,view=v,target=t)
                for a in p:
                    for readout in ('original','prolong'):
                        h1,h2=[p[a][k] if readout=='original' else f[a+'_'+k] for k in ('h1','h2')]
                        rrows.append(dict(**sub,arm=a,readout=readout,**material(p[a]['x'],ref),**held(h1,h2,ref),
                          cost=0. if readout=='original' else float(f[a+'_wall']),device=str(f['device']),defect=f[a+'_cost'][3]))
                for h in ('h1','h2'):
                    e=unit(h,p['x'][h]-ref[h+'_70'],ref);b=unit(h,p['BAE'][h]-p['x'][h],ref)
                    corr=unit(h,f['BAE_'+h]-p['BAE'][h],ref)
                    cross.append(dict(**sub,held=h,base=sq(e),movement=sq(b),cross_m=2*(e.conj()*b).real.mean(),
                          coarse_bae=sq(e+b),readout=sq(corr),cross_f=2*((e+b).conj()*corr).real.mean(),new=sq(e+b+corr)))
                a=p['x']['x'].ravel();z=ref['x_projected'].ravel();norm=np.linalg.norm(z)
                for l,k in enumerate(('heat','mean','scalar','cov','both')):
                    step=s[k+'_dx']
                    pr=held(*(s[h]+s['d'+h][l] for h in ('h1','h2')),ref)
                    trows.append(dict(**sub,arm=k,rel_l2=np.linalg.norm(a+step-z)/norm,
                           step=np.linalg.norm(step)/norm,outside=np.sum((a+step<0)|(a+step>5.5)),**pr))
                d=dict(**sub,**{k:s[k].item() for k in ('sdev','forward_defect','probe_fd','rank','threshold','detector','dof',
                            'v1_vr','capped_vr','conditional_vr','empirical_vr','null_accept','wall','cpu','gpu_mem')})
                d['trigger']=int(d['detector']>d['threshold'])
                d['device']='NVIDIA L4' if str(s['device'])=='cuda' else str(s['device'])
                prows.append(d)
                delta=p['BAE']['x'].ravel()-a
                np.testing.assert_allclose(s['parts'].sum(1),delta,atol=1.e-10)
                for l,m in enumerate([s['s']<=1,(s['s']>1)&(s['s']<=10),(s['s']>10)&(s['s']<=100),s['s']>100,None]):
                    part=s['parts'][:,l]
                    row=dict(**sub,band=l,naxis=int(m.sum()) if m is not None else len(a)-len(s['s']),
                          movement=np.linalg.norm(part)/norm,move_fraction=part@part/(delta@delta),
                          error_contrib=part@(2*(a-z)+delta)/(norm**2),
                          retained=np.median(s['curvature'][m]) if m is not None and np.any(m) else np.nan)
                    for h in ('h1','h2'):
                        u=unit(h,s['d'+h][5+l],ref);b=unit(h,s['d'+h][-1],ref)
                        e=unit(h,s[h]-ref[h+'_70'],ref)
                        row[h+'_move']=np.sqrt(sq(u))
                        row[h+'_contrib']=np.mean((u.conj()*(2*e+b)).real)
                        row[h+'_closure']=np.sqrt(sq(unit(h,p['BAE'][h]-s[h],ref)-b))
                    srows.append(row)
    pairs=['n','view'];score=['rel_l2','h1_sigma','h2_sigma']
    for dest,rows,keys1,meas in [('fixed',rrows,['arm','readout'],score+['cost']),
                                 ('factorial',trows,['arm'],score+['step','outside']),
                                 ('innovation',prows,[],['trigger','v1_vr','capped_vr','conditional_vr','empirical_vr','null_accept','wall']),
                                 ('modes',srows,['band'],['movement','move_fraction','error_contrib','retained','h1_move','h2_move','h1_contrib','h2_contrib']),
                                 ('cross',cross,['held'],['base','movement','cross_m','coarse_bae','readout','cross_f','new'])]:
        csvout(dest,rows);csvout(dest+'_summary',group(rows,pairs+keys1,meas))
    print('A1',len(rrows),'fixed readouts,',len(trows),'local alternatives')
if __name__=='__main__':pilot()
