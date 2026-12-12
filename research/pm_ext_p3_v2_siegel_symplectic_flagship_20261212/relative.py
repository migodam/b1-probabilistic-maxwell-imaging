"""Exposed follow-up of the relative Loewner certificate on the six historical objects."""
from certify import *
def run():
    des=load(H/'legal/design.npz'); rows=[]
    for t in c.TARGETS:
        for r in samples(t):
            f=load(out/'features'/(r['id']+'.npz'))
            s,p=f['s'],f['p'];l=r['band']
            var=f['cov'].diagonal().real[off]
            phys=var-abs((p-des['background_s'][l])[i,j])**2-.0025**2
            scores=[]
            for name,vv in [('model',var),('predictive',var+abs((p-s)[i,j])**2),('thermal',phys)]:
                W=L(abs(s[i,j])*np.sqrt(vv.clip(min=1e-24)))
                score=eigvalsh(L(f['C']),W)[0]
                scores.append((name,score,W))
            save(out/'spectral'/(r['id']+'.npz'),**{q:W for q,_,W in scores})
            rows.extend(dict(**r,kind=q,score=v) for q,v,_ in scores)
    def validate(t,scene):
        truth=load(H/'vault'/f'{t}.npz')['fine_s']
        f=load(out/'features'/(scene['id']+'.npz'))
        W=load(out/'spectral'/(scene['id']+'.npz'))[scene['kind']]
        e=f['p']-mirror(truth[scene['band'],:n,:n])
        ce=(f['s'][i,j].conj()*e[i,j]).real
        return eigvalsh(L(ce),W)[-1],np.linalg.eigvalsh(L(f['C']-ce))[0]
    for t in c.TARGETS:
        cal={}
        for r in rows:
            if r['obj']==t:continue
            e,_=validate(r['obj'],r);cal[r['kind']]=max(e,cal.get(r['kind'],0))
        for r in rows:
            if r['obj']==t:
                r['tau']=cal[r['kind']];r['issued']=int(r['score']>r['tau']+1e-10)
    for r in rows:
        e,l=validate(r['obj'],r)
        r.update(err=e,covered=int(e<=r['tau']),oracle=int(e<r['score']),positive=int(l>0),
                 false=int(l<=0 and r['issued']))
    write(E/'relative.csv',rows)
    for k in ['model','predictive','thermal']:
        print(k,[sum(x[nm] for x in rows if x['kind']==k) for nm in ('issued','covered','oracle','positive','false')])
if __name__=='__main__':run()
