"""Bounds on the smallest common ball of predictions. No labels or hidden observations."""
from seal_batch import *
from itertools import combinations
import math
def enclose(points,names):
    P=np.stack([np.r_[z.real,z.imag] for z in points])
    P=P-P[:1]
    best,lower=float('inf'),-1.
    ids=np.arange(len(P))
    for k in range(1,len(P)+1):
        for subset in combinations(ids,k):
            x=P[list(subset)]
            if k==1:
                w=np.ones(1)
            else:
                d=x[1:]-x[0]
                H=d@d.T
                if np.linalg.matrix_rank(H)<k-1:continue
                alpha=np.linalg.solve(H,.5*np.diag(H))
                w=np.r_[1.-alpha.sum(),alpha]
                if min(w)<-1.e-10:continue
                w=w.clip(0.);w/=w.sum()
            c=w@x
            radius=np.linalg.norm(P-c,axis=1).max()
            dual=math.sqrt(w@np.sum((x-c)**2,axis=1))
            lower=max(lower,dual)
            if radius<best:
                best=radius
                chosen=''.join(names[i] for i in subset)
                weights=' '.join(format(z,'.11g') for z in w)
    half=max(np.linalg.norm(P[i]-P[j])*.5 for i,j in combinations(ids,2))
    assert lower>=(half-1.e-8) and abs(best-lower)<1.e-8*max(1.,best)
    return dict(upper=best,lower=lower,half_diameter=half,dual_gap=best-lower,active=chosen,weights=weights)
def main():
    _,batch=verify()
    jobslist=list(csv.DictReader((E7/'jobs.csv').open()))
    out=[];tick,c0=clock(),cpu()
    for case,_ in batch:
        if case['group']=='stress' or case['arm']!='A':continue
        key={k:case[k] for k in ['group','target','snr']}
        panels=[q for q in jobslist if all(q[k]==str(v) for k,v in key.items()) and q['arm'] in ('A','X','L','V','C')]
        assert len(panels)==5
        valid=[q for q in panels if float(q['fit_sigma'])<=2.5]
        n=[q['arm'] for q in valid]
        scope='A' in n and len(n)>=2
        result=dict(**key,admissible=''.join(n),count=len(n),eligible=int(scope),
                  charged_all_s=sum(float(q['charged_s']) for q in panels),
                  dispatch_all_s=sum(float(q['dispatch_s']) for q in panels))
        if scope:
            outputs={'h1':[],'h2':[]}
            for q in valid:
                name=Y/f"results/{q['group']}/{q['task']}.npz"
                sig=read(name.with_suffix('.json'))['sigma']
                with np.load(name) as p:
                    a=p['end_h1'].ravel()
                    b=take_upper(p['end_h2'])
                    assert a.size==768 and b.size==240
                    outputs['h1'].append(a/(sig*math.sqrt(1536)))
                    outputs['h2'].append(b/(sig*math.sqrt(480)))
            for tag in outputs:
                z=enclose(outputs[tag],n)
                result.update({tag+'_'+k:v for k,v in z.items()})
            for k in ('lower','upper','half_diameter'):
                result['R_'+k]=max(result['h1_'+k]/9,result['h2_'+k]/12)
            result['incompatible']=int(result['R_lower']>1.)
            assert result['incompatible']==int(result['R_upper']>1.)
        out.append(result)
        delay=(cpu()-c0)/.22-(clock()-tick)
        if delay>.025:time.sleep(delay)
    assert len(out)==24
    write_csv(E7/'ambiguity.csv',out)
    print('No-label prediction envelopes',len(out),'available',sum(r['eligible'] for r in out),
         'incompatible',sum(r.get('incompatible',0) for r in out))
if __name__=='__main__':main()
