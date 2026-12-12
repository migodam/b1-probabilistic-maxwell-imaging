"""Conditional analysis only. Analytic resampling of thermal noise on sealed predictions, never of training noise."""
from pathlib import Path
import argparse,os,csv,json
import numpy as np
from scipy.special import ndtr
from scipy.stats import ncx2
D=Path(__file__).resolve().parent;U=D.parent;J=U.parents[1]/'.artifacts'/U.name
E=D/'evidence';Y=J/D.name
ORIG=J.parent/'port_maxwell_highres_3d_benchmark_20261211'
PEC=J/'cavity_contrast'
def read(f):return json.loads(f.read_text())
def write(name,rows):
    with (E/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def real_dot(a,b):return float(np.vdot(a,b).real)
def vec(w,x):
    if w=='h2':
        i,j=np.triu_indices(4)
        x=x[...,i,j]
    return x.ravel()
def channel(w,ours,other,truth,seen,sigma,threshold):
    # sigma is the standard deviation of ONE real component. Both estimates face exactly the same new measurement.
    a,b,t,m=[vec(w,q) for q in (ours,other,truth,seen)]
    assert a.shape==b.shape==t.shape==m.shape and sigma>0.
    def gap(x):return real_dot(b-x,b-x)-real_dot(a-x,a-x)
    d=a-b
    mean=gap(t)
    sd=2.*sigma*np.linalg.norm(d)
    p=float(ndtr(mean/sd)) if sd else 0.
    energy=real_dot(a-t,a-t)
    marginal=ncx2.cdf(2*a.size*threshold**2,2*a.size,energy/sigma**2)
    residual=mean+2*real_dot(d,m-t)-gap(m)
    assert abs(residual)<2.e-10*max(sigma*sigma*a.size,abs(mean),abs(gap(m)))
    return dict(n=a.size,mean=mean,sd=sd,win=gap(m)>0,clean_win=mean>0,prob=p,threshold=threshold,
                pass_prob=marginal,absolute=np.linalg.norm(a-m)/(np.sqrt(2*a.size)*sigma)<=threshold,
                identity_error=residual)
def compare(waves,tag):
    # No multiplication across noise levels, methods or correlated repeated recordings.
    rows=[]
    for group,obj,sn,contrast,items in waves:
        r=dict(group=group,target=obj,snr=sn,contrast=contrast)
        for w,d in zip(['h1','h2'],items):
            r.update({w+'_'+k:v for k,v in channel(w,*d).items()})
        r['joint']=r['h1_prob']*r['h2_prob']
        r['joint_pass']=r['h1_pass_prob']*r['h2_pass_prob']
        rows.append(r)
    out=[]
    for g,db,k in sorted(set((r['group'],r['snr'],r['contrast']) for r in rows)):
        records=[r for r in rows if (r['group'],r['snr'],r['contrast'])==(g,db,k)]
        assert len({r['target'] for r in records})==len(records)==6
        s=dict(group=g,snr=db,contrast=k)
        for w in ('h1','h2'):
            s[w+'_won']=sum(r[w+'_win'] for r in records)
            s[w+'_clean_wins']=sum(r[w+'_clean_win'] for r in records)
        for field in ('h1_prob','h2_prob','joint','joint_pass'):
            poly=[1.]
            for r in records:
                p=r[field]
                poly=np.convolve(poly,[1.-p,p])
            assert abs(sum(poly)-1)<1.e-10
            s[field+'_min']=min(r[field] for r in records)
            s[field+'_expect']=sum(r[field] for r in records)
            for n,prob in enumerate(poly):s[field+'_n'+str(n)]=prob
        out.append(s)
    write(tag+'_noise',rows);write(tag+'_counts',out)
    print('Conditional comparisons',len(rows),'group summaries',len(out))
def cavity():
    assert read(PEC/'seal.json')['prediction_seal'] and read(PEC/'factor/seal.json')['prediction_seal']
    with np.load(PEC/'predictions.npz') as records,np.load(PEC/'factor/predictions.npz') as extra:
        assert np.array_equal(records['ids'],extra['ids'])
        arms=list(records['arms'])
        for j,path in enumerate([J.parent/'port_maxwell_highq_parasitic_20261209/closed_modal/sealed.npz',PEC/'confirmation/sealed.npz']):
            with np.load(path) as t:
                for i in range(6):
                    pos=6*j+i
                    def get(w,k):return extra[w][pos] if k=='L' else records[w][pos,arms.index(k)]
                    for a,b in [('N','C0'),('L','C0'),('N','L'),('B','C0'),('B','N'),('B','D'),('P','C0')]:
                        from scipy.stats import chi2
                        channels=[]
                        for w,n in [('h1',8),('h2',80)]:
                            channels.append((get(w,a),get(w,b),t[w+'_clean'][i],t[w+'_raw'][i],
                                           .0002/np.sqrt(2),np.sqrt(chi2.ppf(.995,2*n)/(2*n))))
                        yield ('replay','new')[j],records['ids'][pos],75,a+'-'+b,channels
def opened():
    assert read(E/'seal.json')['complete'] and read(E/'parent_seal.json')['complete']
    for inp in csv.DictReader((E/'jobs.csv').open()):
        g=inp['group'];db=inp['snr'];id=inp['target']
        if g=='stress' or inp['arm']!='A':continue
        src={'old':ORIG,'new':J/'confirmation','offset':J/'offset_panel','shift':J/'shift_panel'}[g]
        first=Y/'results'/g/(inp['task']+'.npz')
        with np.load(first) as z,np.load(first.with_name(first.stem[:-1]+'C.npz')) as c,np.load(src/'vault'/(id+'.npz')) as t:
            for k in ('C','G','I','L','base'):
                pieces=[]
                for w,lim in [('h1',9.),('h2',12.)]:
                    one=z['U_'+w];other=c['U_'+w] if k=='C' else z[k+'_'+w]
                    pieces.append((one,other,t[w+'_clean'],t[w+'_'+db],float(t[w+'_sigma_'+db]),lim))
                yield g,id,int(db),'A-'+k,pieces
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('group',choices=['cavity','open'])
    name=q.parse_args().group
    compare(cavity() if name=='cavity' else opened(),name)
