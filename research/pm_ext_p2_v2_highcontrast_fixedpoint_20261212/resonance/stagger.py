"""Swap the order of two interventions. Both cohorts are exposed, no new tests."""
from run import *
import grade,swaps,prefix,inspect
from caps import Clipped
def swapper(batch,cohort):
    code=inspect.getsource(swaps.swap)
    assert code.count("'blind/fits'")==code.count("'fresh/legal'")==1
    txt=code.replace("'blind/fits'",repr(batch+'/fits')).replace("'fresh/legal'",repr(cohort+'/legal'))
    scope=vars(swaps).copy()
    exec(compile(txt,'<stage order>','exec'),scope)
    return scope['swap']
def train():
    op=Cosine()
    for cohort,batch,n in [('fresh','blind',12),('challenge','confirm',9)]:
        base=ROOT/'stagger'/cohort
        if (base/'sealed.json').exists():continue
        _,jobs=grade.read_seal(ROOT/batch)
        names=sorted(set(t for t,m,f in jobs if cohort!='challenge' or t!='t08'))
        assert len(names)==n
        swap=swapper(batch,cohort)
        for i,t in enumerate(names):
            keys=[('Port','Soft'),('Soft','Port')]
            if i%2:keys.reverse()
            for a,b in keys:
                dest=base/'fits'/(t+'_'+a+'To'+b)
                if not dest.with_suffix('.npz').exists():swap(op,dest,t,a,b)
        fits=list((base/'fits').glob('*.npz'))
        assert len(fits)==2*n
        files=fits+list((base/'fits').glob('*.csv'))
        (base/'sealed.json').write_text(json.dumps({str(p.relative_to(base)):grade.digest(p) for p in sorted(files)},indent=2))
        print('sealed',cohort,len(fits),flush=True)
def check():
    op=Cosine();ft=Clipped(op,32)
    out=[]
    for name in ('fresh','challenge'):
        base=ROOT/'stagger'/name
        grade.run_grade(base,name)
        prev=None
        for r in grade.read_csv(base/'scores.csv'):
            if r['reference']!='32':continue
            key=r['target']
            if key!=prev:
                ref,p=prefix.setup(op,name,key);prev=key
            a,b=prefix.score(op,ft,r,base,ref,p,dev=True)
            out.extend(a)
    assert len(out)==42
    save_csv(ROOT/'stagger/replay.csv',out)
    bundle('stagger')
if __name__=='__main__':
    if '--score' in sys.argv:check()
    else:
        train()
        subprocess.run([sys.executable,'-B','-u',__file__,'--score'],check=True)
