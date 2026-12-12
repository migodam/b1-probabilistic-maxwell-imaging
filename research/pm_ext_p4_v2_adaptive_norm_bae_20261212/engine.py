"""One legal observation. Route by instrument fields only; never load any truth or sibling observation."""
import os,sys,json,argparse,tempfile,time
from pathlib import Path
for var in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[var]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'.artifacts'/HERE.name
def public(path,keys=None):
    with np.load(path,allow_pickle=False) as p:return {k:p[k] for k in (p.files if keys is None else keys)}
def scan(y,sigma,design):
    sys.path.insert(0,str(HERE/'codes'))
    from detect import scan as detect,variants,LIMIT
    from pilot import refit
    g=design['gamma'][:4];table,choices=variants(design['codes'])
    t=time.perf_counter();cpu=time.process_time()
    pilot=refit(design,g,y,sigma,('Student',))
    a=detect(pilot['s'][:,0],design,g,y,sigma,table,choices)
    b=a
    if a['decision'].any():
        s=refit(design,a['gamma'],y,sigma,('Student',))
        b=detect(s['s'][:,0],design,a['gamma'],y,sigma,table,choices)
    if not b['decision'].any():
        np.testing.assert_array_equal(b['code'],design['codes'])
        np.testing.assert_allclose(b['gamma'],g,rtol=0,atol=2.e-15)
        b['gamma']=g.copy()  # Preserve the supplied table exactly across math libraries.
    return dict(**b,threshold=LIMIT,first=a['score'],rounds=1+int(a['decision'].any()),
                   detector_s=time.perf_counter()-t,cpu_detector=time.process_time()-cpu)
def open_field(p,d,n,tmp,extra=False):
    y,sig=p['y'],float(p['sigma'])
    if y.shape==(4,16,16):
        v='ideal';route='base';data={};sc={}
    elif y.shape==(4,24,4,4):
        v='coded';sc=scan(y,sig,d);route='auto' if sc['decision'].any() else 'base'
        data=dict(gamma=sc['gamma'],weights=np.ones((4,24)))
    else:raise ValueError('unknown acquisition shape')
    import image_run
    from transfer import move
    image_run.OUT=tmp
    image_run.write_npz(tmp/'legal/packet.npz',y=y,sigma=sig,**data)
    image_run.write_npz(tmp/'legal'/f'design{n}.npz',**d)
    image_run.fit_one('packet',n,v,route,['mid'])
    res=public(tmp/'image'/f'packet_{route}_mid.npz')
    if extra:
        from refine import run_pass
        if extra=='contact' and (n!=12 or v!='coded'):
            raise ValueError("contact refinement is defined only for the 12-grid switched array")
        force=extra=='contact' and route=='auto'
        res=run_pass(tmp,res,n,v,y,data.get('gamma',d['gamma'][:4]),d['gamma'],sig,
                     'fixed23' if force else 'adapt',data.get('weights'))
        if extra=='contact':res.update(contact_trigger=force,discrepancy=bool(res['source_rms']>res['cutoff']))
    res.update(x_projected=move(res['x'],n),path=route,**{'alert_'+k:w for k,w in sc.items()})
    return res
def chamber(p,tmp,bands):
    os.environ['B2_OUT']=str(tmp)
    sys.path.insert(0,str(HERE/'b'))
    import run as fit
    if bands is None:bands=len(p['freq'])
    assert bands in (1,3)
    packet={k:v if k in ('codes','active') else v[:bands] for k,v in p.items()}
    np.testing.assert_array_equal(packet['freq'],fit.FREQ[:bands])
    fit.init();settings=fit.assemble(packet)
    fit.fit(0,packet,settings,'adaptive')
    return public(fit.output(0,bands,'adaptive'))
def broad(p,folder,tmp):
    os.environ['PM_V2_FREQ_RUN']=str(tmp)
    sys.path.insert(0,str(HERE/'freq'))
    from front_v2 import run_case
    from infer import evidence,corrected,same,Fit,local,curve,rational,now
    name=str(p['ab'])+'.npz'
    assert Path(name).name==name
    run_case(folder/name);front=public(tmp/'cache'/name)
    c=p['c'];d=evidence(front,c)
    fit=Fit(front,np.stack([front['B'],c]),'GLS') if same(d) else corrected(front,c,d)
    init,row=local(fit,now())
    z,back=curve(fit,init,row['fit_s'])
    out,meta=rational(fit,init,row['fit_s'],z,back)
    return dict(**out,**{'alert_'+k:v for k,v in d.items()},model=json.dumps(meta,default=float))
def audit():
    sys.path.insert(0,str(HERE.parent/'port_maxwell_highres_3d_benchmark_20261211'))
    from contract import write_npz
    for n in (12,16):
        d=public(OUT/'legal'/f'design{n}.npz')
        for i in range(6):
            key=f'n{n}_{i}_coded.npz'
            file=OUT/'decisions'/key
            if not file.exists():
                p=public(OUT/'legal'/key,['y','sigma'])
                result=scan(p['y'],float(p['sigma']),d)
                write_npz(file,**result)
            with np.load(file) as z:print('decisions',key,int(z['decision'].sum()),float(z['detector_s']),flush=True)
            print('SAVED',file.relative_to(OUT),flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('packet',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--design',type=Path);ap.add_argument('--grid',type=int,choices=(12,16))
    ap.add_argument('--ab-dir',type=Path);ap.add_argument('--bands',type=int,choices=(1,3))
    passes=ap.add_mutually_exclusive_group()
    passes.add_argument('--refine',action='store_true',help='Optional discrepancy step for the free-space field protocol')
    passes.add_argument('--contact-refine',dest='refine',action='store_const',const='contact',
                        help='Additional 12-grid study. Refine if a contact changed or the discrepancy test fired.')
    args=ap.parse_args()
    if args.out.exists() or args.out.suffix!='.npz':raise FileExistsError('supply an unused .npz path')
    args.out.parent.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=args.out.parent) as loc,np.load(args.packet,allow_pickle=False) as p:
        tmp=Path(loc)
        if {'y','sigma'}<=set(p.files):
            assert args.grid and args.design
            d=public(args.design,('gamma','background_s','codes','frequency_ghz'))
            ans=open_field(p,d,args.grid,tmp,args.refine)
        elif args.refine:raise ValueError("--refine requires the field protocol")
        elif {'target_raw','empty_standard_raw'}<=set(p.files):
            ans=chamber(p,tmp,args.bands)
        elif {'ab','c'}<=set(p.files) and args.ab_dir:
            ans=broad(p,args.ab_dir,tmp)
        else:raise ValueError('unknown observation or missing acquisition design')
        with args.out.open('xb') as f:np.savez_compressed(f,**ans,total_wall=time.perf_counter()-start)
if __name__=='__main__':
    if sys.argv[1:]==['audit']:audit()
    else:main()
