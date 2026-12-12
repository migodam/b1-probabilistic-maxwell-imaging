"""Re-estimate shrinkage by leaving out one entire independent prior material per fold."""
from stage import *
import csv,tempfile,shutil
def run():
    RESULTS=HERE/'results'
    RESULTS.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True,parents=True)
    rows=[]
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        path=Path(folder)
        (path/'prior').mkdir()
        for p in (T/'prior').glob('grid*.npz'):shutil.copyfile(p,path/'prior'/p.name)
        os.environ['PM_A_RUN']=str(path)
        sys.path.insert(0,str(V1))
        from a_metric import prior_cv
        for n in (12,16):
            prior_cv(n)
            with np.load(path/'moments'/f'n{n}.npz') as a,np.load(T/'moments'/f'n{n}.npz') as b:
                for k in ['rho','loo_loss','columns','intercept','beta','band_variance']:
                    np.testing.assert_allclose(a[k],b[k],rtol=1.e-8,atol=1.e-10)
                cfg=json.loads((path/'moments'/f'n{n}.json').read_text())
                for j,v in enumerate(cfg['shrinkage_grid']):
                    for i,loss in enumerate(a['loo_loss'][:,j]):
                        rows.append(dict(n=n,prior=i,held_bands=4,rho=v,selected=int(v==a['rho']),nll=loss))
    with (RESULTS/'prior_cv.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
