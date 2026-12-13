from engine import *
from concurrent.futures import ProcessPoolExecutor
def run(path):
    f=O/'sensitivity'
    raw=np.load(path)['wave'];n=raw.shape[-1];t=tick()
    profile=prepare(raw,setup(n),DEFAULT);elapsed=tick()-t
    for m in [.8,1.2]:
        dst=f/f'{path.stem}_{m}.npz'
        if dst.exists() and dst.with_suffix('.json').exists():continue
        a,d=calibrate(wave=raw,policy=Policy(penalty=m,sensitivity=m),profile=profile,controls=False)
        save(dst,**a,profile_cost=elapsed);dump(dst.with_suffix('.json'),d)
        print(path.stem,m,a['status'],flush=True)
def measure():
    from score import DENSE
    rows=[]
    assert (O/'sensitivity/sealed.json').exists()
    for item in json.loads((O/'blind/vault/key.json').read_text()):
        d=item['design'];q,b=[board_api.circuit(d,r,frequency=DENSE*1e9) for r in [True,False]]
        for m in [.8,1.2]:
            with np.load(O/'sensitivity'/f"{item['token']}_{m}.npz") as a:
                r=dict(name=item['name'],mult=m,status=str(a['status']),cpu=a['time'][1],ab_cpu=a['profile_cost'][1])
                if r['status']=='ok':
                    e=100*norm(evaluate(a,DENSE,m)-q)/norm(q-b)
                    r.update(max_fit=e.max(),order=int(a['orders'][weights(a,m).argmax()]),jumps=int(a['jump'].sum()),dropped=int(a['drop'].sum()))
                rows.append(r)
    wcsv('sensitivity.csv',rows)
if __name__=='__main__':
    if 'replay' not in sys.argv:
        with ProcessPoolExecutor(2) as pool:list(pool.map(run,sorted((O/'blind/legal').glob('*.npz'))))
        names=sorted(p.name for p in (O/'sensitivity').glob('*.npz'))
        assert len(names)==24
        dump(O/'sensitivity/sealed.json',names)
    measure()
