"""Post-seal scoring of the large matched modal sections."""
from replay import *
from large_fit import Assembly,FINE,ROOT
from refine_score import project_to_fine
from score import test,metrics,res
def grade():
    rows=[];mat={}
    for k in (70,114):
        op=Assembly(k)
        for p in sorted((ROOT/'fits').glob(f'*_{k}_*.npz')):
            name,_,method=p.stem.rsplit('_',2)
            ref=BASE/'depth'/f'n32_k{k}'/'legal'/f'{name}.npz'
            with np.load(p) as d:
                assert hashlib.sha256(ref.read_bytes()).hexdigest()==str(d['sha'])
                x=d['x'];idx=int(d['idx'])
            h=list(csv.DictReader(p.with_suffix('.csv').open()))
            assert float(h[idx]['train'])==min(float(v['train']) for v in h if float(v['sec'])<=90.)
            mat[p.stem]=x
            S,H,cert=measure(FREQ,op.lam,op.mat(x))
            for n in ([24,32] if k==70 else [32]):
                with np.load(BASE/str(n)/'vault'/f'{name}.npz') as z:xs=z['xs']
                with np.load(BASE/'depth'/f'n{n}_k{k}'/'offline'/f'{name}.npz') as z:w=dict(z)
                xt=project_to_fine(xs,n);mask=project_to_fine((xs>=.30).astype(float),n)
                mat[name+'_ref'+str(n)]=xt
                J=(x>=.3).astype(float);hit=J@mask
                iou=hit/(J.sum()+mask.sum()-hit)
                rel=np.sqrt(1+((x@x)-2*x@xt)*(n/FINE)**3/(xs@xs))
                v=metrics(x,xt)
                for lab,pred,t,b,noisy in [('fit',S[:-1],w['S'][:-1],w['b'][:-1],w['sn'][:-1]),
                    ('H1',H[:-1],w['H'][:-1],w['hb'][:-1],w['hn'][:-1]),
                    ('H2',S[-1],w['S'][-1],w['b'][-1],w['sn'][-1])]:
                    v[lab]=res(pred,t,b);v[lab+'n']=res(pred,noisy,b)
                    v[lab+'sigma']=norm(pred-noisy)/np.sqrt(pred.size)/NOISE
                if n==32:assert abs(v['fitn']-float(h[idx]['train']))<1e-8
                v['pass']=int(v['iou']>.5 and v['rel']<.5 and max(v['H1'],v['H2'])<.30)
                rows.append(dict(case=name,method=method,k=k,reference=n,selected=idx,wall=h[-1]['sec'],cpu=h[-1]['cpu'],
                    warm=h[-1]['warm'],assembly=h[-1]['assembly'],selected_s=h[idx]['sec'],audits=len(h),
                    reason=h[-1]['reason'],rel_fine=rel,iou_fine=iou,max_res=max(float(s['residual']) for s in h),**v))
    save_csv(ROOT/'scores.csv',rows)
    np.savez_compressed(ROOT/'estimates.npz',**mat)
if __name__=='__main__':
    start=time.monotonic()
    call('large_fit.py')
    files=sorted(ROOT.glob('fits/*.npz'))
    assert len(files)==15
    receipt={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (ROOT/'sealed.json').write_text(json.dumps(receipt,indent=2))
    print('sealed',len(files),time.monotonic()-start,flush=True)
    grade()
    assert all(hashlib.sha256(f.read_bytes()).hexdigest()==receipt[str(f.relative_to(ROOT))] for f in files)
    with ZipFile(BASE.parent/'pec_large.zip','w',ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(ROOT))
    print('complete',time.monotonic()-start,flush=True)
