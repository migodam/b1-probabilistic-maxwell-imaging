"""Paired H2/H12 score changes on identical coarse and refined materials."""
import json
from time import perf_counter,process_time
import numpy as np
from b_transfer import VARIANTS,WORK
from b_replay import inventory
from score_b import write,read,OUT,up
from b_model import contract,RUN,BASE
from subcell import prolong

def vec(a,g):
    return contract.take_upper(a) if g=='h2' else a.flatten()

def parts(e,h,tag,r):
    hs=np.vdot(h,h).real
    es=np.vdot(e,e).real
    cross=np.vdot(e,h).real
    plus=np.linalg.norm(e+h)**2
    np.testing.assert_allclose(plus-es,hs+2*cross,atol=1.e-12)
    r.update({tag+'_increment':np.sqrt(hs),tag+'_cosine':cross/np.sqrt(es*hs) if hs>0 else 0.,
              tag+'_energy':hs,tag+'_cross':2*cross,tag+'_squared_change':plus-es})

def main():
    t,c=perf_counter(),process_time()
    seal=json.loads((WORK/'complete.json').read_text())
    names={f'{name}_{mode}.npz' for name in inventory() for mode in VARIANTS}
    assert seal['complete'] and set(seal['files'])==names and len(names)==96
    with np.load(RUN/'legal'/'design.npz') as z:gamma=z['gamma'][-1]
    rows=[];physics=[];material=[]
    known={(r['case'],r['method']):r for r in read(OUT/'b_readout.csv')}
    for k,path in inventory().items():
        case,m=k.split('_',1)
        with np.load(RUN/'vault'/f'{case}.npz') as z:v=dict(z)
        data={}
        for mode,file in [('native',path),('cpu',RUN/'readout'/f'{k}.npz')]+[(i,WORK/f'{k}_{i}.npz') for i in VARIANTS]:
            with np.load(file) as z:
                data[mode]={g:z[g] for g in ('h2','h12')}
                if mode=='native':eps=z['eps']
                if mode not in VARIANTS:continue
                a=json.loads(z['audit'].item())
                S=z['s']
                assert a['max_original_residual']<3.e-6 and a['n']==32 and a['frequency']==7.2
                np.testing.assert_allclose(contract.coded(S[:16,:16],gamma),z['h2'],rtol=1.e-11,atol=1.e-13)
                np.testing.assert_allclose(contract.held_probe_response(S,gamma),z['h12'],rtol=1.e-11,atol=1.e-13)
                ledger=a['ledger']
                physics.append(dict(case=case,method=m,mode=mode,device=z['device'].item(),wall_s=float(z['wall_s']),
                    cpu_s=float(z['cpu_s']),residual=a['max_original_residual'],main_spectral_norm_s=a['main_spectral_norm_s'],
                    load_gap=a['loading_relative'],rhs=ledger['forward_solve_rhs'],gmres_rhs=ledger.get('gmres_rhs',0),
                    cpu_fallback=ledger.get('mps_cpu_fallback_calls',0)))
        ref=v['eps32'][-1]
        e1=np.linalg.norm(up(eps[-1])-ref)/np.linalg.norm(ref-BASE)
        e2=np.linalg.norm(prolong(eps)[-1]-ref)/np.linalg.norm(ref-BASE)
        material.append(dict(case=case,method=m,repeat=e1,interface=e2,difference=e2-e1))
        for g in ('h2','h12'):
            for site in ('70','clean'):
                target=v[g+'_'+site]
                denom=np.sqrt(2*vec(target,g).size)*float(v[g+'_sigma_70'])
                residual={tag:vec(d[g]-target,g)/denom for tag,d in data.items()}
                row=dict(case=case,method=m,group=g,version=site)
                row.update({tag:np.linalg.norm(u) for tag,u in residual.items()})
                old=g+('_clean' if site=='clean' else '')+'_sigma'
                np.testing.assert_allclose(row['native'],float(known[case,m]['native_'+old]),rtol=1.e-10)
                np.testing.assert_allclose(row['cpu'],float(known[case,m][old]),rtol=1.e-10)
                for tag,x,y in [('grid','native','repeat'),('plane','repeat','interface'),('both','native','interface')]:
                    parts(residual[x],residual[y]-residual[x],tag,row)
                    row[tag+'_ratio']=row[y]/row[x]
                row['cpu_mps_discrepancy']=np.linalg.norm(residual['cpu']-residual['interface'])
                row['plane_beyond_gap']=int(abs(row['repeat']-row['interface'])>row['cpu_mps_discrepancy'])
                rows.append(row)
    write('b_transfer_physics.csv',physics)
    write('b_transfer.csv',rows)
    write('b_transfer_material.csv',material)
    summary=[]
    for group in ('h2','h12'):
        for site in ('70','clean'):
            for arm in ('all',*sorted({r['method'] for r in rows})):
                chosen=[r for r in rows if r['group']==group and r['version']==site and arm in ('all',r['method'])]
                stats=dict(method=arm,group=group,version=site,n=len(chosen))
                for key in ('native','repeat','interface','grid_ratio','plane_ratio','both_ratio','grid_cosine','plane_cosine','grid_energy','plane_energy','grid_cross','plane_cross'):
                    stats['median_'+key]=np.median([r[key] for r in chosen])
                for tag in ('grid','plane','both'):
                    stats[tag+'_better']=sum(r[tag+'_ratio']<1 for r in chosen)
                    stats[tag+'_cos_positive']=sum(r[tag+'_cosine']>0 for r in chosen)
                stats['max_gap']=max(r['cpu_mps_discrepancy'] for r in chosen)
                stats['plane_beyond_gap']=sum(q['plane_beyond_gap'] for q in chosen)
                summary.append(stats)
                if arm in ('all','multi_JTV'):
                    print(group,site,arm,*(round(stats['median_'+h],5) for h in ('native','repeat','interface','grid_ratio','plane_ratio')),
                          *(stats[tag+'_better'] for tag in ('grid','plane','both')),stats['max_gap'],stats['plane_beyond_gap'])
    print('Material improved',sum(r['difference']<0 for r in material),'of',len(material))
    write('b_transfer_summary.csv',summary)
    write('b_transfer_cost.csv',[dict(wall_s=perf_counter()-t,cpu_s=process_time()-c)])
if __name__=='__main__':main()
