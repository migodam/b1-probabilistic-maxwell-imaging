"""Extra numerical dual search for unresolved or one-direction known-assembly comparisons.
No layout, weight, echo or inverse observation changes in this search.
"""
from certificates import *
def refine(level):
    dest=STORE/f'{level}_sphere_mix.json'
    if dest.exists():return read(dest)
    t=d.clock()
    with profiles(level,'sphere') as (F,ops):
        D,runs=improve(F,ops,96)
        b,codes,vv,err=mixedcheck(ops,D)
        assert err<1e-6
        safe(jb.out/'mixture.npz',D=D,runs=runs)
        row=dict(solver=level,background='sphere',assembly='known',method='mixture',states=26244,
              trace=(np.trace(D)+512e-10)/(1+2e-10),prior=0.,bound=b,cap=int(np.floor(b+1e-6)),check=err,
              **{'max_'+str(i):v for i,v in enumerate(vv,1)},**{'arg_'+str(i):int(v) for i,v in enumerate(codes,1)},**d.runtime(t))
        d.dump(dest,row)
        print(level,'sphere',b,err,flush=True)
    return row
def assemble():
    base=cb.csvread(DATA/'bounds.csv')
    allrows=base+[read(p) for t in ('*_sphere_mix.json','*_joint_extra.json') for p in sorted(STORE.glob(t))]
    record('all_bounds.csv',allrows)
    rows=[]
    for row in cb.csvread(DATA/'metrics.csv'):
        if row['layout']!='S2':continue
        k=row['solver'];bg=row['background'];rule=row['assembly']
        # Inclusion of extra nuisance variables can only decrease information.
        permitted=['known'] if rule=='known' else ['known','soft'] if rule=='soft' else ['known','removed','soft']
        group=[r for r in allrows if r['solver']==k and r['background']==bg and r['assembly'] in permitted]
        if not group:continue
        b=min(group,key=lambda r:float(r['bound']))
        rows.append(dict(solver=k,background=bg,schedule=row['schedule'],assembly=rule,
            used=b['assembly'],method=b['method'],bound=b['bound'],S1_cap=b['cap'],S2_rank=row['rank'],
            odd=row['odd'],margin=int(row['rank'])-int(b['cap']),above=int(int(row['rank'])>int(b['cap']))))
    record('comparison.csv',rows)
if __name__=='__main__':
    for lv in sys.argv[1:]:refine(lv)
    assemble()
