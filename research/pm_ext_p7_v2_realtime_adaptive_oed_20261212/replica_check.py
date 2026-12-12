"""CPU reproducibility on the pilot and scheduling overlaps. Uses only predictions."""
from study import *
from io_utils import save,relative

def run():
    rows=[]
    pilot=W/'remote/pred/four_cubes_s70_k24_empty.npz'
    for f in [pilot,*sorted((W/'duplicates').glob('*.npz'))]:
        v=load(f);p=load(W/'pred'/f.name)
        q=load(W/'legal'/f.name)
        for field in ('y','sigma','codes','held'):
            assert np.array_equal(v['input_'+field],p['input_'+field])
        assert np.array_equal(p['input_y'],q['y']) and np.array_equal(p['input_codes'],q['codes'])
        m,i=(p,v) if f==pilot else (v,p)
        row=dict(session=f.stem,primary_cpu='M4' if f==pilot else 'i9',duplicate_path=str(f.relative_to(W)))
        for name,z in [('m4',m),('i9',i)]:
            for k in ('objective','nfev','converged','cpu_s','setup_s','fit_s','predict_s','mvp','max_resid'):
                row[name+'_'+k]=z[k].item()
        for k in ('x','h1','h2','train_pred','objective'):
            row[k+'_relative_to_primary']=relative(v[k],p[k])
        rows.append(row)
    assert len(rows)==7 and all(r['m4_nfev']==r['i9_nfev'] for r in rows)
    save(EV/'cpu_overlap.csv',rows)
    print('Paired checking runs',len(rows))
    for f in ('x','h1','h2','train_pred','objective'):print(f,max(r[f+'_relative_to_primary'] for r in rows))
if __name__=='__main__':run()
