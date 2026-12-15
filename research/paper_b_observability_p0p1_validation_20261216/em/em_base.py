"""Geometry, contrasts and raw matrix output conventions shared by the independent EM solvers."""
import os
for name in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import numpy as np,sys,csv,json,time,resource
HERE=Path(__file__).resolve().parent
RUN=Path(os.environ.get('PB_EM_STORE',HERE.parents[2]/'.artifacts'/HERE.parent.name/'em'))
if (RUN/'lib').is_dir():sys.path.insert(0,str(RUN/'lib'))
LEVELS={'L1':(.090,10,1,1),'L2':(.067,14,2,1),'L3':(.048,18,3,1)}
TONES=(2700,3000,3150,3500)
ETA=376.730313668
RS=.15
SIZE=np.array([.76,.66,.56])
MOUNT=.0003/(299792458./3.e9)
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
def start():return time.perf_counter(),time.process_time()
def timer(t):
    return dict(elapsed_s=time.perf_counter()-t[0],cpu_s=time.process_time()-t[1],peak_mib=rss())
def save(p,**kw):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.part')
    with temp.open('wb') as file:np.savez_compressed(file,**kw)
    temp.replace(p)
def sheet(p,rows):
    with Path(p).open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(dict.fromkeys(c for row in rows for c in row)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def load(p):
    with np.load(p,allow_pickle=False) as packet:return dict(packet)
def geom(arm):
    if arm not in ('S1','S2'):raise ValueError(arm)
    data=json.loads((HERE.parent/'locked'/'designs.json').read_text())[arm]['geometry']
    ctr=[];axis=[];long=[];short=[];disp=[]
    for face in range(4):
        n=np.eye(3)[face%2]*(1 if face<2 else -1)
        side=np.eye(3)[1-face%2];up=np.eye(3)[2]
        for j in range(3):
            if j==1:
                ix=face;keys=('r','u','z','tilt');w=side
            else:
                ix=face*2+(j==2);keys=('b','br','bz','bt');w=(j-1)*side
            r,u,z,theta=(data[k][ix] for k in keys)
            rad=np.deg2rad(theta)
            ctr.append(n*r+w*u+up*z)
            long.append(np.cos(rad)*up+np.sin(rad)*side)
            short.append(np.cos(rad)*side-np.sin(rad)*up)
            disp.append([MOUNT*n,MOUNT*w,MOUNT*up])
    return dict(ctr=np.array(ctr),v=np.array(long),w=np.array(short),move=np.array(disp),roof=data.get('roof',0.))
def sphere():
    coords=(np.indices((8,8,8)).reshape(3,-1).T-3.5)*.03
    shifts=(np.indices((7,7,7)).reshape(3,-1).T-3)*.03/7
    return 1.5*np.sum(np.linalg.norm(coords[:,None]+shifts,axis=2)<=.075,axis=1)/343.
def path(arm,lvl,f,bg):return RUN/f'{arm}_{lvl}_{f}_{bg}.npz'
def mesh_path(arm,lvl):return RUN/'mesh'/f'{arm}_{lvl}.npz'
def rel(u,v):return np.linalg.norm(u-v)/max(np.linalg.norm(v),1.e-30)
