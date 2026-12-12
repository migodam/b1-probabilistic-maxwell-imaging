"""Post-hoc stage attribution and integration sensitivity for the sealed confirmation."""
import inspect,subprocess,itertools
import swaps,grade,prefix
from run import *
from caps import Clipped

def crossed():
    # Reuse the *identical* warm-start accounting. Only the two input directories change.
    code=inspect.getsource(swaps.swap)
    assert code.count("'blind/fits'")==code.count("'fresh/legal'")==1
    dep=vars(swaps).copy()
    exec(compile(code.replace("'blind/fits'","'confirm/fits'").replace("'fresh/legal'","'challenge/legal'"),
                 '<challenge swap>','exec'),dep)
    base=ROOT/'cross'
    op=Cosine()
    keys=[('Port','Bare'),('Soft','Bare'),('SoftPort','Bare'),('Bare','SoftPort'),('DBIM','SoftPort'),('CIE','SoftPort')]
    extra=[key for key in itertools.permutations(('Bare','Port','Soft','SoftPort'),2) if key not in keys]
    assert len(extra)==8
    seal,jobs=grade.read_seal(ROOT/'confirm')
    names=sorted(set(t for t,m,f in jobs))
    assert len(names)==10
    if not (base/'sealed.json').exists():
        for t in names:
            for a,b in keys+(extra if t=='t08' else []):
                dest=base/'fits'/(t+'_'+a+'To'+b)
                if not dest.with_suffix('.npz').exists():dep['swap'](op,dest,t,a,b)
            print('crossed',t,flush=True)
        fits=list((base/'fits').glob('*.npz'))
        assert len(fits)==68
        files=fits+list((base/'fits').glob('*.csv'))
        (base/'sealed.json').write_text(json.dumps({str(p.relative_to(base)):grade.digest(p) for p in sorted(files)},indent=2))
    print('sealed cross 68',flush=True)

def score():
    op=Cosine();ft=Clipped(op,32);base=ROOT/'cross'
    grade.run_grade(base,'challenge')
    for k in ['cross','confirm']:
        src=ROOT/k
        grade.read_seal(src)
        prev=None;pieces=[];mesh=[]
        for r in grade.read_csv(src/'scores.csv'):
            if r['reference']!='32':continue
            key=r['target']
            if key!=prev:
                ref,p=prefix.setup(op,'challenge',key)
                prev=key
                print('checking',k,key,flush=True)
            a,b=prefix.score(op,ft,r,src,ref,p,dev=(k=='cross'))
            pieces.extend(a);mesh.extend(b)
        save_csv(base/(k+'_prefix.csv'),pieces)
        if mesh:
            assert len(mesh)==200
            save_csv(base/'confirm_remesh.csv',mesh)
    bundle('cross')
if __name__=='__main__':
    if '--score' in sys.argv:score()
    else:
        crossed()
        subprocess.run([sys.executable,'-B','-u',__file__,'--score'],check=True)
