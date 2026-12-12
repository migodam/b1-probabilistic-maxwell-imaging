"""For a fresh Colab VM. No Drive, IOP data, saved optimizer or local GPU needed.

The CUDA arm is a supplemental 16-column forward test. It must not be mixed
with the published CPU inversion timing. The CPU arm only runs on request.
"""
from pathlib import Path
import argparse, csv, os, platform, shutil, subprocess, sys
from time import perf_counter
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
D=Path(__file__).resolve().parent
DATA=D.parents[1]/'.artifacts'/D.name/'acquisition'
def run_case(xp, x,g0,b,c,u,alpha,count):
    x,g0,b,c,u=[xp.asarray(z,dtype=xp.complex128) for z in (x,g0,b,c,u)]
    g=g0-b@u@c
    eye=xp.eye(len(x),dtype=g.dtype)
    port=xp.eye(b.shape[1],dtype=g.dtype)
    X=(alpha*x)[:,None]
    norm=xp.linalg.norm
    rhs=X*b
    den=norm(rhs)
    # The actual physical current is J = alpha*x*E. The CIE coordinate is J/alpha.
    ref=xp.linalg.solve(eye-X*g0,rhs)
    exact=xp.linalg.solve(eye-X*g,rhs)
    def restore(j):
        return xp.linalg.solve((port-u@c@j).T,j.T).T
    exact_check=float(norm(restore(exact)-ref)/norm(ref))
    assert exact_check<1e-8
    for name in ['CIE6','DR']:
        if name=='CIE6':
            step_scale=1/(1+6*x[:,None])
        else:
            ki=xp.linalg.inv(g+1j*eye)
            left=1j/(1-1j*X)
        j=xp.zeros_like(b)
        for step in range(count+1):
            diff=j-X*(b+g@j)
            if step in (0,1,2,4,8,16,count) or step%32==0:
                rel=float(norm(diff)/den)
                jo=restore(j)
                ro=float(norm(jo-X*(b+g0@jo))/den)
                err=float(norm(jo-ref)/norm(ref))
                yield dict(method=name,step=step,loaded=rel,physical=ro,current_error=err,exact_undo=exact_check)
                if (rel<1e-9 and ro<1e-8) or rel>1e8:break
            if step<count:
                if name=='CIE6':j-=step_scale*diff
                else:j-=ki@(left*diff)
def smoke():
    g=np.diag([.2j,.4j,-.4+.1j])
    b=np.array([[1,.2j],[.3,.1j],[.2,-.3j]])
    rows=list(run_case(np,np.array([.1,.25,.4]),g,b,.3j*b.T,.1*np.eye(2),1+.02j,200))
    for method in ('CIE6','DR'):
        last=next(r for r in reversed(rows) if r['method']==method)
        print(last)
        assert last['current_error']<1e-8
def cuda(out,limit):
    import cupy as cp
    import spectrum3d as sp
    if cp.cuda.runtime.getDeviceCount()<1:raise RuntimeError('This branch requires a CUDA runtime')
    dev=cp.cuda.runtime.getDeviceProperties(0)['name']
    if isinstance(dev,bytes):dev=dev.decode()
    print(dev,'CuPy',cp.__version__)
    with (out/'cuda_forward.csv').open('x',newline='') as file:
        writer=None
        for case in sp.EXTRA:
            fx=sp.Fixture(12,3.)
            with np.load(DATA/'vault'/(case+'.npz')) as z:
                x,g,b,fft=sp.matrices(fx,z['x_projected'])
            for matched in (0,1):
                cp.cuda.Stream.null.synchronize()
                t=perf_counter()
                for row in run_case(cp,x,g,b,fx.port_factor*b.T,matched*fx._P,fx.alpha,limit):
                    cp.cuda.Stream.null.synchronize()
                    row.update(device=dev,cupy=cp.__version__,case=case,matched=matched,
                               mhz=3000,n=len(x),fft_check=fft,cumulative_case_s=perf_counter()-t)
                    if writer is None:
                        writer=csv.DictWriter(file,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    if row['step']%256==0:print(case,matched,row['method'],row['step'],row['physical'],flush=True)
            cp.get_default_memory_pool().free_all_blocks()
def cpu(out,mode):
    print(platform.platform(),flush=True)
    def launch(script,*argv):
        subprocess.run([sys.executable,'-u','-B',str(D/script),*map(str,argv)],check=True,cwd=D.parents[1])
    if mode=='truth':
        # Match the directory names expected by the archived fine-grid generator.
        source=out/'parent'
        for sub,source_grid in (('',DATA),('mps_16x32',DATA/'ref32')):
            for kind in ('legal','vault'):
                shutil.copytree(source_grid/kind,source/sub/kind)
        launch('acquisition/replay.py','--source',source,'--dest',out/'fresh')
        return
    if mode=='inverse':
        # The fitting subtree contains no held channels until the new predictions are sealed.
        shutil.copytree(DATA/'legal',out/'acquisition/legal')
        for script,argv in [('invert',['--workers',1]),('cpu_replay',['--workers',1,'--main-first']),
                            ('invert',['--mode','seal']),('cpu_replay',['--seal'])]:
            launch('synthetic/'+script+'.py','--root',out,*argv)
        shutil.copytree(DATA/'vault',out/'acquisition/vault')
        launch('synthetic/evaluate.py','--root',out,'--output',out/'scored')
        launch('synthetic/tables.py','--output',out/'scored')
        return
    if mode=='dense':
        import spectrum3d as sp
        sp.OUT=out/'spectra3d'
        sp.OUT.mkdir(exist_ok=True)
        for case in sp.EXTRA:
            for matched in (0,1):sp.single(DATA,case,3.,matched)
    else:
        import t4_endpoint as ep
        import verify_bound as vb
        # Keep the archived results read-only. Work from the two published material arrays.
        (out/'results/t4').mkdir(parents=True,exist_ok=True)
        for case in ep.CASES.values():
            shutil.copyfile(ep.OUT/(case+'.npz'),out/'results/t4'/(case+'.npz'))
        ep.HERE=vb.HERE=out
        ep.OUT=vb.OUT=out/'results/t4'
        if mode=='bounds':vb.all_bounds();vb.tighten()
        else:ep.full()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['smoke','cuda','dense','bounds','endpoints','truth','inverse'])
    parser.add_argument('--steps',type=int,default=2048)
    parser.add_argument('--output',type=Path,default=Path('cloud_results'))
    opts=parser.parse_args()
    if opts.mode=='smoke':smoke()
    else:
        folder=opts.output/opts.mode
        folder.mkdir(parents=True,exist_ok=False)
        if opts.mode=='cuda':cuda(folder,opts.steps)
        else:cpu(folder,opts.mode)
