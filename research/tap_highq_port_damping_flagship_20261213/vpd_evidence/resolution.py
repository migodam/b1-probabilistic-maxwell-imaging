"""A4 cross-grid free-voxel stress. Usage in RESOLUTION_ZH.md."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for group in ('OPENBLAS', 'OMP', 'MKL', 'VECLIB_MAXIMUM'):
    os.environ[group+'_NUM_THREADS' if group != 'VECLIB_MAXIMUM' else group+'_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import field as fld

FREQ = fld.fc * np.array([.997,1.022,1.067,1.10,1.185,1.246,1.318])
Q, SNR, NT, SS = 300, 60., 20, 4
IDS = ('s01','s02','s03','s04','s05','s06','s07','s08')
LARGE = ('s03','s05')
SMALL = ('VPD','DBIM','Reverse')
FINE = ('VPD','DBIM')
NAMES = dict(zip(IDS,('Austria3','gap7.5','gap3.75','gap1.875','layers','mixed','loss','bored')))

def prism(v,lo,hi):
    return (lo<=v)&(v<=hi)

def truth(i):
    # 30-mm region, arithmetic cell averages of contrast and conductivity.
    line=(np.arange(NT*SS)+.5)*30/(NT*SS)-15
    x,y,z=np.ix_(line,line,line)
    def ball(a,b,c,r):
        return (x-a)**2+(y-b)**2+(z-c)**2<=r*r
    if i==1:
        ring=prism(x*x+(y+3.75)**2,5.25**2,9.375**2)&(abs(z)<=2.625)
        eyes=ball(-5.25,8,0,2.8)|ball(5.25,8,0,2.8)
        val=(ring|eyes)*8.
    elif i in (2,3,4):
        gap=(7.5,3.75,1.875)[i-2]
        val=(
            (abs(x)-3.75-gap/2)**2+y*y+z*z<=3.75**2)*8.
    elif i==5:
        r2=x*x+y*y+z*z
        val=np.where(prism(r2,3.75**2,6.75**2),5.,
                     np.where((r2>6.75**2)&(r2<=9.375**2),11.,0.))
    elif i==6 or i==7:
        val=ball(-5.75,1.,.5,5.25)*11. + (
            (abs(x-6.)<=4.5)&(abs(y+1.)<=5.25)&(abs(z-.5)<=4.875))*3.
    elif i==8:
        outer=(abs(x)<=12.)&(abs(y)<=4.5)&(abs(z)<=3.75)
        through=(abs(x)-5.)**2+y*y<=2.5**2
        val=(outer&~through)*11.
    else: raise KeyError(i)
    sigma=val*(np.where(x<0,.075,.026) if i==7 else .004)
    def mean(v): return v.reshape((NT,SS)*3).mean((1,3,5))
    return mean(val),mean(sigma)

def capture(out):
    from capture import currents
    vault=out/'truth'
    obs=out/'obs'
    for path in [vault,obs]:
        path.mkdir(parents=True,exist_ok=True)
    for i,key in enumerate(IDS,1):
        if (obs/(key+'.npz')).exists():continue
        t0=perf_counter()
        x,sigma=truth(i)
        pos=x>0
        kernel=fld.cavity(NT,Q,f=FREQ,mask=pos,level=1)
        signal=[];blank=[];audit=[]
        print('capture',key,'active voxels',pos.sum(),flush=True)
        for f,G in zip(FREQ,kernel):
            chi=x+1j*sigma*fld.fc/f
            wave,err,bg=currents(G,chi[pos][None,:],1.)
            w=wave[0]
            margin=np.linalg.svd(fld.cal(w),compute_uv=False)[0]
            sym=np.linalg.norm(w[:16]-w[:16].T)/np.linalg.norm(w[:16])
            assert sym<1e-8 and margin<1+1e-9
            audit.append([f,err[0],sym,margin])
            signal.append(w);blank.append(bg)
            del G
        signal=np.array(signal);blank=np.array(blank)
        seed=734860+ (6 if i==7 else i)
        S=fld.noise(fld.cal(signal[:-1]),fld.cal(blank[:-1]),SNR,seed)
        wall=perf_counter()-t0
        np.savez_compressed(vault/(key+'.npz'),x=x,sigma=sigma,f=FREQ,T=signal,T0=blank,
            audit=audit,wall=wall,seed=seed,n=NT,samples=SS,q=Q,snr=SNR,tag=NAMES[key])
        np.savez_compressed(obs/(key+'.npz'),S=S,f=FREQ[:-1],q=Q,snr=SNR)
        print('sealed',key,'wall %.3fs'%wall,'error %.3g'%np.max(np.array(audit)[:,1]),flush=True)

def data(out,keys):
    def packet(key):
        with np.load(out/'obs'/(key+'.npz')) as d:
            assert d['q']==Q and d['snr']==SNR
            np.testing.assert_array_equal(d['f'],FREQ[:-1])
            return d['S']
    return np.stack([packet(key) for key in keys])

def meta():
    import torch
    return dict(torch=torch.__version__,cuda=torch.version.cuda,device=
        torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',numpy=np.__version__)

def small(out):
    from optimizer import Trial,standard,rt,sync,schedule,System,t
    save=out/'fit8'
    save.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    cores=[(g,b[:,:16].copy(),d[:16,:16].copy())
        for g,b,d in fld.build(8,Q,f=FREQ[:-1])]
    sy=System([cores],FREQ[:-1])
    rev=System([cores[::-1]],FREQ[:-1][::-1].copy())
    sync();setup=perf_counter()-start
    (save/'machine.json').write_text(json.dumps(dict(**meta(),setup=setup)))
    print(meta(),'n8 setup',setup,flush=True)
    for b in (0,1):
        keys=IDS[4*b:4*b+4]
        for method in SMALL[b:]+SMALL[:b]:
            path=save/('b%d_%s.npz'%(b,method))
            if path.exists():continue
            sync();start=perf_counter()
            S=data(out,keys)
            task=standard(rev,S[:,::-1].copy()) if method=='Reverse' else standard(sy,S)
            tr=Trial(task,cap=45.0)
            tr.entered=start
            tr.run({'VPD':'Port','DBIM':'DBIM','Reverse':'Hop'}[method],steps=10,tv=.0016)
            tr.save(save/'writing.npz')
            (save/'writing.npz').replace(path)
            print('sealed',path.name,round(tr.wall,3),tr.stop[0],len(tr.log),flush=True)
            del tr

def read8(out,key,method):
    b,r=divmod(IDS.index(key),4)
    with np.load(out/'fit8'/('b%d_%s.npz'%(b,method))) as z:
        time=z['clock'][:,-1]
        k=int(z['idx'][r])
        assert k==np.argmin(z['raw'][time<=z['cap'],r])
        assert np.array_equal(z['states'][k,r],z['x'][r])
        return dict(x=z['x'][r].reshape(8,8,8),wall=float(z['wall']),idx=k,train=float(z['train'][r]),
                    cap=float(z['cap']),stop=str(z['stop'][r]),count=len(time),batch=4,
                    max_err=float(z['error'][:,r].max()))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['capture','small','large','score','score8','tables'])
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--n',type=int,choices=(12,16))
    args=parser.parse_args()
    out=args.out.resolve()
    if args.mode=='capture':capture(out)
    elif args.mode=='small':small(out)
    elif args.mode=='large':
        from resolution_solver import large
        for n in ([args.n] if args.n else [12,16]):large(out,n)
    else:
        from resolution_score import score
        score(out,args.mode)

if __name__=='__main__':main()
