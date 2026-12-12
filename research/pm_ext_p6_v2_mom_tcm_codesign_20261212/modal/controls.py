"""Fixed-geometry controls after selection, with explicit per-tone echo mismatch."""
from prediction import *
from study import path

def models(name,g,f):
    # Read an existing parent cache, with an independent in-memory fallback.
    files=[path(name,f,'main',n) for n in (5,6)]
    if all(p.is_file() for p in files):
        def fetch(p):
            with np.load(p) as raw:
                assert json.loads(str(raw['g']))==g
                return raw['z'],raw['e'],raw['G'],complex(raw['q'])
        return fetch(files[0]),fetch(files[1])
    kernel_ready()
    return tuple(d.sims(g,f,'main',[5,6],True))

def main():
    start=now()
    cfg=json.loads((ROOT.parent/'data'/'choices.json').read_text())
    rows=[];full=[]
    fs=cfg['baseline']['fs']
    inputs={(tag,f):models(cfg[tag]['name'],cfg[tag]['g'],f) for tag in ['baseline','fin'] for f in fs}
    ref=[]
    for geo,circuit in [('baseline','baseline'),('baseline','original'),('baseline','fin'),('fin','baseline'),('fin','fin')]:
        train=[];held=[];diff=[];per=[]
        for j,f in enumerate(fs):
            m,a=inputs[(geo,f)]
            z,e,G,q=m
            L=d.loads(cfg[circuit],f)
            z6=d.material(a,d.ball(6))[0]
            y=d.echo(a[0],z6,L,f)
            if geo=='baseline' and circuit=='baseline':ref.append(y)
            delta=y-ref[j];diff.append(delta)
            _,JA,_,JH=d.deriv(z,e,q,L,f)
            zc,ec=d.material(m,d.ball(5))
            _,cJA,_,cJH=d.deriv(zc,ec,q,L,f)
            train.append((JA,cJA));held.append((JH,cJH))
            per.append(dict(geometry=geo,circuit=circuit,GHz=f,first_dB=y[0],sphere_dB=y[1],
                            delta_first=delta[0],delta_sphere=delta[1]))
        rows.extend(per);maxerr=np.abs(diff).max(axis=0)
        for j,state in enumerate(['empty','ball']):
            AA=np.concatenate([pair[j] for pair in train]);HH=np.concatenate([pair[j] for pair in held])
            result=compare(AA,HH)[0]
            full.append(dict(geometry=geo,circuit=circuit,state=state,**result,
                             max_first_dB=maxerr[0],max_sphere_dB=maxerr[1]))
    table('factorial_echo.csv',rows);table('factorial.csv',full);save('factorial_cost.json',cost(start))
if __name__=='__main__':main()
