"""Recalculate headline metrics from locked PEC arrays, independently of its scoring code."""
from study import *
from io_utils import read,relative
from functools import lru_cache
PEC=Path(os.environ.get('P7V2_PEC',W/'cavity')).resolve()
PANELS={'pec':'objects.csv','expanded':'expanded/objects.csv','fast544':'expanded/fast544.csv','ensemble':'ensemble/objects.csv'}
def cases():
    for family,filename in PANELS.items():
        for r in read(U/'cavity'/filename):yield family,r
def base_dir(fam):
    return PEC/('' if fam=='pec' else fam)
def path(fam,r):
    f=base_dir(fam);nm=r['observation_id']+'.npz'
    pref=['continuation','predictions']
    if r.get('integrated_check',False):pref.insert(0,'roundoff')
    return next(f/fld/nm for fld in pref if (f/fld/nm).exists())
@lru_cache(None)
def truth(n):return load(PEC/'vault'/(n+'.npz'))
def check():
    data=[]
    fields={'material':0.,'iou':0.,'fpr':0.,'h1':0.,'h2':0.,'duration':0.}
    raw={}
    for family,r in cases():
        n=r['target'];s=int(r['snr']);k=int(r['k']);b=r['arm'];nm=r['observation_id']
        q=load(base_dir(family)/'scans'/(nm+'.npz'));z=load(path(family,r));v=truth(n)
        assert len(q['codes'])==len(set(map(tuple,q['codes'])))==k
        x=z['x'].reshape((6,)*3);t=v['x']
        pred=x>=.3;obj=t>=.3
        a=relative(x,t);iou=(pred&obj).sum()/(pred|obj).sum();fp=(pred&~obj).sum()/(~obj).sum()
        errs=dict(material=abs(a-r['rel_l2']),iou=abs(iou-r['iou_30']),fpr=abs(fp-r['fpr']))
        errs['duration']=abs(k/2-(1.032+.012*k+4*q['dwell'].sum()+r['exposed_s']))
        values=[a,iou,fp]
        for h in ('h1','h2'):
            y=z[h];real=v[h+'_raw'];empty=v[h+'_empty']
            if h=='h2':
                ix,iy=np.triu_indices(4)
                y,real,empty=[arb[...,ix,iy] for arb in (y,real,empty)]
            xh=relative(y-empty,real-empty)
            errs[h]=abs(xh-r[h+'_noisy_contrast_relative'])
            values.append(xh)
        assert max(errs.values())<1.e-8,(family,nm,errs)
        for key,x0 in errs.items():fields[key]=max(fields[key],x0)
        raw[family,n,s,k,b]=np.array([a,*values[3:],r['local_snr']])
        data.append(dict(panel=family,id=nm,source=str(Path('cavity')/path(family,r).relative_to(PEC)),n=k,
            target=n,snr=s,arm=b,material=a,iou=iou,fpr=fp,h1=values[3],h2=values[4],
            converged=r['converged'],max_deviation=max(errs.values())))
    assert len(data)==len(raw)==740
    results=[]
    counts=[]
    for family,b,ref,baseline in [('pec','serial','pec','empty'),('pec','async','pec','empty'),
        ('pec','oracle','pec','empty'),('expanded','serial','expanded','empty'),
        ('expanded','async','expanded','empty'),('ensemble','uniform','pec','empty'),
        ('pec','serial','ensemble','uniform'),('ensemble','p_serial','ensemble','p_static'),
        ('ensemble','p_async','ensemble','p_static'),('ensemble','p_serial','pec','empty')]:
        by=[]
        for n in sorted(set(r['target'] for r in data)):
            by.append(np.mean([np.log(raw[family,n,s,24,b]/raw[ref,n,s,24,baseline]) for s in SNRS],axis=0))
        ratios=np.exp(np.mean(by,axis=0))
        results.append(dict(family=family,arm=b,baseline_family=ref,baseline=baseline,l2=ratios[0],
           h1=ratios[1],h2=ratios[2],local_snr=ratios[3],l2_wins=int(sum(row[0]<0 for row in by))))
    save_csv(EV/'pec_crosscheck.csv',data)
    save_csv(EV/'pec_crosscheck_pairs.csv',results)
    print(len(raw),fields)
    write_json(EV/'pec_audit.json',dict(rows=len(raw),max_error=fields))
if __name__=='__main__':check()
