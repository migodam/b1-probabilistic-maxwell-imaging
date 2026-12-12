"""No target waves or object labels in layout search."""
from engine import *

def search():
    t=time.perf_counter();cpu=time.process_time()
    tune=-isolated()[0].imag
    candidates=[BASE,dict(BASE,closed=False)]
    for r in (.238,.211,.185,.175):
        for pol in (0,1,5,3,7,15):
            candidates.append(dict(closed=True,r=r,pol=pol,shift=.016))
    rows=[]; costs=[];passed=[]
    for idg,g in enumerate(candidates):
        ch=Chamber(g)
        z,e=ch.fields(5)
        if idg==0: reference=echo(z,ACTIVE,tune,0)
        costs.append(dict(id=idg,ndof=len(ch.z),sec=ch.cost,asym=ch.sym,
                          zrecip=rel(z,z.T),passivity=la.svdvals(all_s(z,tune))[0]))
        for js in (product(range(3),repeat=4) if idg>1 else [(1,)*4]):
            active=tuple(3*i+j for i,j in enumerate(js))
            for off in (range(-100,101,10) if idg>1 else [0]):
                ret=echo(z,active,tune,off)
                r=dict(id=idg,**g,active='-'.join(map(str,active)),off=off,echo=ret,delta=ret-reference)
                rows.append(r)
                if idg<2 or abs(r['delta'])<=.30:
                    s,ii=network(z,active,tune,off)
                    v=spectrum(jac(hfields(e,ii)))
                    passed.append(dict(**r,**metrics(v)))
        print('geometry',idg,'n inside',len(passed),'t',round(time.perf_counter()-t,2),flush=True)
    table(OUT/'screen.csv',rows)
    table(OUT/'search.csv',passed)
    table(OUT/'assembly.csv',costs)
    if len(passed)==2:
        r=min(rows[2:],key=lambda r:abs(r['delta']))
        chosen=r
    else:chosen=max(passed[2:],key=lambda r:(r['rank'],r['phi']))
    designs={}
    for arm,r in zip(['closed','open','mixed'],[passed[0],passed[1],chosen]):
        designs[arm]=dict(g=candidates[r['id']],active=list(map(int,r['active'].split('-'))),off=r['off'],tune=tune)
    dump(OUT/'selection.json',dict(designs=designs,summary=[passed[0],passed[1],chosen],
           count=len(rows),matched=len(passed)-2,sec=time.perf_counter()-t,cpu=time.process_time()-cpu,peak_MiB=rss()))
    print((OUT/'selection.json').read_text())

if __name__=='__main__':search()
