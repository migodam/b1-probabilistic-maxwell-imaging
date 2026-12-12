"""Minimax error of *one fixed prediction*, for every two-grid pair of archived truths."""
from moments import *
E=HERE/'evidence'
E.mkdir(exist_ok=True)
def record(dest,group,name,lab,versions):
    u,v=versions
    a,base=u
    b,base2=v
    d1=norm(a-base);d2=norm(b-base2)
    assert d1>0 and d2>0
    r=norm(a-b)/(d1+d2)
    z=(d2*a+d1*b)/(d1+d2)
    assert max(abs(norm(z-a)/d1-r),abs(norm(z-b)/d2-r))<1e-12
    dest.append(dict(cohort=group,case=name,field=lab,L24=d1,L32=d2,difference=norm(a-b),
             minimax=r,impossible_at_30=int(r>=.3),min_required_change=max(0.,(r-.30)*(d1+d2))))
def run():
    out=[]
    for cohort in ('fixed','fresh'):
        for p in sorted((ROOT/cohort/'offline').glob('*.npz')):
            with np.load(p) as d:
                for group,key,blank,sl in [('fit','S','b',slice(None,-1)),('H1','H','hb',slice(None,-1)),('H2','S','b',-1)]:
                    for version,prefix in [('clean',''),('noisy','n')]:
                        field=key.lower()+'n' if prefix else key
                        record(out,cohort,str(d['case']),group+'_'+version,
                               [(d[field+q][sl],d[blank+q][sl]) for q in ['24','32']])
    base=ROOT.parent/'acquisition'
    for p in sorted((base/'vault').glob('*.npz')):
        with np.load(p) as a,np.load(base/'ref32/vault'/p.name) as b:
            for key in ['h1','h2']:
                for suffix in ('clean','70'):
                    def view(x):
                        if key=='h1':return x
                        i,j=np.triu_indices(4)
                        return x[...,i,j]
                    record(out,'open',p.stem,key.upper()+('_clean' if suffix=='clean' else '_noisy'),
                           [(view(z[key+'_'+suffix]),view(z[key+'_blank'])) for z in (a,b)])
    save_csv(E/'common_prediction.csv',out)
    for label in ['fixed','fresh','open']:
        for field in ['H1_clean','H2_clean','H1_noisy','H2_noisy']:
            rows=[r for r in out if r['cohort']==label and r['field']==field]
            if not rows:continue
            v=[r['minimax'] for r in rows]
            print(label,field,len(v),'incompatible',sum(r['impossible_at_30'] for r in rows),
                'range %.5f--%.5f'%(min(v),max(v)))
if __name__=='__main__':run()
