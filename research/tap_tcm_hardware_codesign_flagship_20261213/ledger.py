"""Offline observation inventory, measured stage clocks and paired tests."""
import csv,json,sys
from pathlib import Path
from design import np,la
import design as d,instrument as ins,score as sc,acquire,hardware as h,stage
from atlas import rows,families
def times(p,keys=('sec','cpu','MiB')):
    return {k:float(p[k]) for k in keys}
def inventory():
    D=d.DATA
    out=[]
    for p in sorted((D/'offline/waves').glob('*.npz')):
        m,e,c,f=p.stem.split('_');a=np.load(p)
        out.append(dict(metal=m,env=e,cohort=c,f=int(f)*.001,n=int(a['n']),N=len(a['z']),dof=int(a['dof']),eq=a['err'].max(),recip=a['recip'].max(),**times(a)))
    d.table(D/'truth_cost.csv',out)
    clocks=[]
    for group in ['calibration','legal','fits','errata','continuation']:
        for p in sorted((D/group).rglob('*.npz')):
            z=np.load(p)
            if 'sec' not in z.files:continue
            clocks.append(dict(path=p.relative_to(d.ROOT),stage=group if p.name!='reads.npz' else 'score',
                **times(z),setup_sec=float(z.get('setup_sec',0.)),setup_cpu=float(z.get('setup_cpu',0.))))
    d.table(D/'costs.csv',clocks)
    models=[json.loads(p.read_text()) for p in sorted((d.SCR/'models').glob('*.json'))]
    if models:d.table(D/'mesh.csv',models)
    br=[]
    for key in ['new','confirm','old']:
        X,ids=acquire.truth(key);z=families(key)
        for j,x in enumerate(X):
            br.append(dict(cohort=key,id=ids[j],family=z[j],grid=x.shape[0],floor8=d.geometry(d.resample(x,8),x)['rel'],floor10=d.geometry(d.resample(x,10),x)['rel']))
    d.table(D/'specimens.csv',br)
    for cohort in ['new','confirm','old']:
        for arm in ['S1','S2']:
            for env in (['main','fine','coarse','tol50','tol100'] if cohort=='new' else ['main']):
                data={}
                for f,k in [(3.,'H'),(h.TEST,'O')]:
                    y=sc.truth_wave(arm,env,cohort,f)
                    rng=np.random.default_rng(13122027+round(f*1000)+(dict(new=381,old=0,confirm=976)[cohort]))
                    eps=h.SIG*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))
                    data[k]=y;data[k+'_obs']=y+eps
                np.savez_compressed(D/'offline'/f'hold_{arm}_{env}_{cohort}.npz',**data)
    held=[]
    for r in rows(D/'samples.csv'):
        if r['env']=='main' and r['loss']=='primary' and r['cohort']!='old':
            held.append(dict(id=r['id'],arm=r['arm'],clean=int(float(r['dual'])),
                noisy=int(max(float(r['H_obs']),float(r['O_obs']))<=.10),
                own_noisy=int(max(float(r['H_own_obs']),float(r['O_own_obs']))<=.10)))
    d.table(D/'observed_checks.csv',held)
    ab=[]
    for env in ['coarse','fine','tol100','tol50','Q30','Q80','pin','split']:
        for arm in ('S1','S2','S3'):
            tag=arm+'_'+env+'_new'
            a=np.load(D/'legal'/(tag+'.npz'));b=np.load(D/'legal'/(arm+'_main_new.npz'))
            if env=='split':continue # different dwells, geometry, codebook
            ab.append(dict(arm=arm,env=env,delta_s0=d.rel(a['empty'],b['empty']),s0_absolute=d.rms(a['empty']-b['empty']),
                delta_y=d.rel(a['y'],b['y']),bare=d.rel(a['zopen'],b['zopen'])))
    d.table(D/'drift.csv',ab)
def pairs():
    src=rows(d.DATA/'samples.csv')
    table=[]
    for key in ('new','confirm','old'):
        for a,b in [('S2','S1'),('S3','S1'),('S3','S2'),('S3','VV')]:
            def collect(arm):return [r for r in src if (r['cohort'],r['arm'],r['loss'],r['env'])==(key,arm,'primary','main')]
            aa,bb=collect(a),collect(b)
            assert [r['id'] for r in aa]==[r['id'] for r in bb]
            diff=np.asarray([float(x['rel'])-float(y['rel']) for x,y in zip(aa,bb)])
            rng=np.random.default_rng(87198)
            # Preserve all four families of the new batches. No claim of a population CI.
            if key=='old':idx=rng.integers(0,6,(10000,6))
            else:
                types=families(key)
                idx=np.column_stack([rng.choice(np.flatnonzero(np.array(types)==t),(10000,2)) for t in sorted(set(types))])
            lo,hi=np.quantile(np.mean(diff[idx],axis=1),[.025,.975])
            table.append(dict(arm=a,base=b,cohort=key,mean=diff.mean(),low=lo,high=hi,win=sum(diff<0),n=len(diff)))
    d.table(d.DATA/'paired_resamples.csv',table)
if __name__=='__main__':inventory();pairs()

