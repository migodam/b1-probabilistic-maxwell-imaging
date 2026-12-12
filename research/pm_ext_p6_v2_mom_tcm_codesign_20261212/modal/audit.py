"""Read saved modal arrays and independently recheck reported scores and branches."""
from common import *
import csv
from prediction import source_tag
labels={'original':('A','baseline','original'),'originalB':('B','baseline','original'),
        'fin':('B','aligned','fin'),'kite':('B','aligned','kite'),
        'C_joint':('C','joint','original'),'D_baseline':('D','baseline','original'),
        'D_combined':('D','combined','original'),'E_mobile':('E','mobile','original')}
def read(p):return list(csv.DictReader(p.open()))
def fetch(j):return json.loads((DATA/j).read_text())
def verify():
    records=[];totals=[]
    for tag,(band,run,name) in labels.items():
        ref=[x for x in read(ROOT.parent/'data'/f'predicted_{band}.csv') if x['run']==run and x['name']==name]
        assert len(ref)==1
        ref=ref[0]
        fs=fetch(tag+'_config.json').get('fs',[2.7,3.,3.3]);sigma=.0002*np.sqrt(len(fs))
        for state in ('empty','ball'):
            JA=[];JH=[]
            for f in fs:
                key=f'{source_tag(tag,f)}_main_{state}_{round(1000*f)}'
                with np.load(DATA/(key+'.npz')) as obj:
                    data={k:obj[k] for k in ('JA','JH','S','T','JA_all','JH_all','reconS','reconT')}
                    assert len(obj['lam'])==1968
                    err={k:rel(data[v],data[k]) for k,v in [('JA','JA_all'),('JH','JH_all'),('S','reconS'),('T','reconT')]}
                    assert max(err.values())<1e-9
                    records.append(dict(arm=tag,state=state,GHz=f,file=key,**err))
                    JA.append(data['JA_all']);JH.append(data['JH_all'])
            def realify(v):
                M=np.vstack(v)
                return np.r_[M.real,M.imag]*(.1*np.sqrt(125)/sigma)
            A=realify(JA);H=realify(JH)
            sv,s,V=la.svd(A,full_matrices=False)
            h=la.svdvals(H)
            ra=sum(s>=1);rh=sum(h>=1)
            parent_rank=int(ref['rank' if state=='empty' else 'ball_rank'])
            weak=la.norm(H@V[s<1].T)/la.norm(H)
            pdiff=abs(weak-float(ref['weak'])) if state=='ball' else None
            assert ra==parent_rank and (pdiff is None or pdiff<1e-8)
            result=next(x for x in read(DATA/(tag+'_main_combined.csv')) if x['cut']=='all' and x['state']==state)
            assert ra==int(result['direct_rankA']) and rh==int(result['direct_rankH'])
            assert abs(weak**2-float(result['miss']))<1e-10
            totals.append(dict(arm=tag,state=state,tones=len(fs),sigma=sigma,
                 active=ra,hidden=rh,parent_active=parent_rank,
                 lambda_A1_share=s[0]**2/(s@s),lambda_H1_share=h[0]**2/(h@h),
                 lastA=s[ra-1],nextA=s[ra],lastH=h[rh-1],nextH=h[rh],weak=weak,
                 abs_weak_parent_diff=pdiff))
    table('audit.csv',records);table('audit_combined.csv',totals)
    # Adjacent signed mass-weighted matches from raw saved currents.
    branch=[]
    for tag in ('original','fin'):
        with np.load(DATA/f'{tag}_trajectory.npz') as obj:
            for name in ('frequency','loading'):
                t=obj[name+'_t'];q=obj[name+'_q'];ov=obj[name+'_overlap'];M=obj['M']
                delta=[]
                for i,ti in enumerate(t):
                    if ti==0:continue
                    old=q[i-1] if ti>0 else q[i+1]
                    num=np.sum(old*(M@q[i]),axis=0)
                    den=np.sqrt(np.sum(old*(M@old),axis=0)*np.sum(q[i]*(M@q[i]),axis=0))
                    delta.append(max(abs(num/den-ov[i])))
                assert max(delta)<1e-10
                branch.append(dict(arm=tag,axis=name,maximum_saved_overlap_error=max(delta)))
    table('audit_tracks.csv',branch)
    attr=read(DATA/'attribution.csv')
    assert all(float(x['score_abs'])<1e-12 for x in attr)
    assert all(abs(float(x['rel'])**2-float(x['even'])-float(x['odd']))<1e-12 for x in attr)
    costs=[]
    for name in ('bare_cost.csv','split_summary.json','original_trajectory.json','fin_trajectory.json','square_trajectory.json')+tuple(sorted(p.name for p in DATA.glob('*_cost.json') if p.stem!='audit_cost')):
        raw=read(DATA/name) if name.endswith('csv') else fetch(name)
        if not isinstance(raw,list):raw=[raw]
        costs.append(dict(task=name,cpu=sum(float(r['cpu_s']) for r in raw),wall=sum(float(r['wall_s']) for r in raw),MiB=max(float(r['cumulative_peak_MiB']) for r in raw)))
    table('costs.csv',costs)
    print('Passed',len(records),'frequency-state checks,',len(totals),'combinations,',len(attr),'estimators')
    print('Task totals, excluding audit',sum(x['wall'] for x in costs), sum(x['cpu'] for x in costs), max(x['MiB'] for x in costs))
if __name__=='__main__':
    t=now();verify();save('audit_cost.json',cost(t))
