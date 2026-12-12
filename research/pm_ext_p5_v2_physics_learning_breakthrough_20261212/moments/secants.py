"""Independent feasible one-sided pairs for the stored 4.60 GHz tangent.
Run on the locked validation trajectories with the CPU FFT implementation. No labels.
"""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,time,sys,json,csv,io,zipfile
D=Path(__file__).resolve().parent
U=D.parent;ROOT=U.parents[1]
H=U.parent/'port_maxwell_highres_3d_benchmark_20261211'
F=U.parent/'port_maxwell_gpu_fresnel_20261207'
J=ROOT/'.artifacts'/U.name/D.name
def pack(path):
    pieces={}
    with np.load(ROOT/'.artifacts'/H.name/'legal/design.npz') as a:pieces['gamma']=a['gamma'][4]
    lock=json.loads((D/'evidence/lock.json').read_text())
    assert (lock['code'],lock['step'],lock['adaptive'])==(1,3,False)
    for i in range(5):
        with np.load(J/'dev'/('val%02d_b1.npz'%i)) as a:
            pieces['x%d'%i]=a['u3_material'].flatten()
            pieces['y%d'%i]=a['directions'][1]
            pieces['t%d'%i]=a['u3_weak']
    data=io.BytesIO()
    np.savez_compressed(data,**pieces)
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in (D/'secants.py',H/'physics.py',F/'refine/kernel3.py'):z.write(f,f.relative_to(ROOT))
        z.writestr('eval.npz',data.getvalue())
def load_full(S,gamma):
    a=np.array([0,4,8,12])
    p=np.setdiff1d(np.arange(16),a)
    assert gamma.shape==(24,12)
    # Solve all incident amplitudes in a single 16x16 system per code.
    M=np.eye(16,dtype=complex)
    amps=np.zeros((24,16),complex);amps[:,p]=gamma
    wave=S[a,:]@np.linalg.solve(M[None,:,:]-amps[:,:,None]*S[None,:,:],np.tile(M[:,a],(24,1,1)))
    out=wave[:,*np.triu_indices(4)].ravel()
    assert len(out)==240
    return out
def test():
    sys.path.insert(0,str(H))
    from physics import Fixture
    start=time.perf_counter()
    setup=time.process_time()
    fixture=Fixture(24,4.60,fine=True,held=False,fft_workers=1)
    init=time.perf_counter()-start
    print('fixture seconds',init,flush=True)
    rows=[];results={}
    with np.load('eval.npz') as z:
        gamma=z['gamma']
        for i in range(5):
            x=z[f'x{i}'];target=z[f't{i}'];d=z[f'y{i}']
            norm=max(abs(d))
            u=np.where(x<=2.75,np.maximum(d,0.),np.minimum(d,0.))
            v=u-d
            assert norm>0. and np.max(abs((u-v)-d))==0.
            cache=[None,None]
            for level,delta in enumerate((.16,.04,.01)):
                tick=time.perf_counter()
                step=delta/norm;raw=[];errs=[]
                for side,dirn in enumerate((u,v)):
                    a=x+step*dirn
                    assert 0.<=a.min()<=a.max()<=5.5
                    s,_,cache[side],err=fixture.evaluate(a,cache=cache[side])
                    y=load_full(s,gamma)
                    results[f'v{i}_{level}_{side}']=y
                    raw.append(y);errs.append(float(err))
                    assert err<=1.e-5
                sec=(raw[0]-raw[1])/step
                rel=float(np.linalg.norm(sec-target)/np.linalg.norm(target))
                inner=np.vdot(target,sec)
                cos=float(inner.real/np.linalg.norm(sec)/np.linalg.norm(target))
                rows.append(dict(idx=i,level=level,amplitude=delta,scale=step,d_inf=norm,
                   rel=rel,cos=cos,field_max=max(errs),setup_s=init,pair_s=time.perf_counter()-tick,
                   total_s=time.perf_counter()-start,cpu_s=time.process_time()-setup))
                print('finite',i,delta,rel,cos,round(rows[-1]['pair_s'],3),flush=True)
            np.savez_compressed('secants.npz',**results)
            with open('secants.csv','w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
                w.writeheader();w.writerows(rows)
    print('closed',len(rows),flush=True)
def readback():
    rows=list(csv.DictReader((J/'secants.csv').open()))
    assert len(rows)==15
    with np.load(J/'secants.npz') as p:
        assert len(p.files)==30
        for row in rows:
            i,j=int(row['idx']),int(row['level'])
            with np.load(J/'dev'/f'val{i:02d}_b1.npz') as z:
                t=z['u3_weak'];d=z['directions'][1]
            delta=float(row['amplitude'])/max(abs(d))
            u=(p[f'v{i}_{j}_0']-p[f'v{i}_{j}_1'])/delta
            assert abs(np.linalg.norm(u-t)/np.linalg.norm(t)-float(row['rel']))<1e-10
            assert abs(float(np.vdot(t,u).real/np.linalg.norm(t)/np.linalg.norm(u))-float(row['cos']))<1e-10
    with (D/'evidence/secants.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    print('verified',len(rows),'pairs')
if __name__=='__main__':
    if sys.argv[1]=='pack':pack(Path(sys.argv[2]))
    elif sys.argv[1]=='compute':test()
    elif sys.argv[1]=='review':readback()
    else:raise ValueError('pack, compute or review')
