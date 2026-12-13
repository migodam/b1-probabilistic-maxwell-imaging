"""Inversion process. Inputs are the training packet, calibrated empty cavity and noise levels."""
from optimizer import *
from contract import *
import json,platform,scipy
def join_measurement(y,ix):
    z=np.zeros((*y.shape[:2],M,M),complex)
    c=np.zeros((M,M),int)
    for j,line in enumerate(ix):
        a,b=np.ix_(line,line)
        z[...,a,b]+=y[:,:,j]
        c[a,b]+=1
    assert (c>0).all()
    return z/c
class Assembled(Task):
    def raw(self,state):return self.acquired.raw(state)
def prepare(sy,S,size):
    if size=='F16':return standard(sy,S)
    g=groups(size)
    ix=t.as_tensor(g,device=DEVICE)
    raw=Task(sy,(ct(S)-ZERO*eye(4))/GAIN,ix)
    if size!='Join':return raw
    full=Assembled(sy,obs(join_measurement(S,g)).unsqueeze(2))
    full.acquired=raw
    return full
def calibrated(q,f,n):
    # Open receiver columns never enter the inverse system.
    cores=[(g,b[:,:M].copy(),d[:M,:M].copy()) for g,b,d in build(n,q,f=f)]
    return System([cores],f)
def fit(label,b,method,size,sy):
    sync();t0=time()
    with np.load(trainfile(label,b,size)) as packet:
        S=packet['S'];snr=packet['snr']
        assert np.all(packet['f']==(sy.f[::-1] if label=='reverse' else sy.f))
    if label=='reverse':S=S[:,::-1].copy()
    task=prepare(sy,S,size)
    ph=label=='phase'
    tr=Trial(task,cap=30 if ph else 45)
    tr.entered=t0
    extra=schedule('Hop',sy.nf,steps=10) if label=='reverse' else None
    if label=='ablation':
        base=schedule('Split',sy.nf,steps=10,peak=12.,soft=40.)
        extra=[(h if method=='First' else 0.,u if method=='Last' else 0.,nf,k) for h,u,nf,k in base]
    tr.run(method,plan=extra,steps=6 if ph else 10,tv=.0016,soft=40,snr=snr,auxsteps=144 if ph else 480)
    return tr
def series(label,folder=None):
    out=ROOT/(folder or ('fit_'+label));out.mkdir(parents=True,exist_ok=True)
    meta=dict(device=t.cuda.get_device_name() if DEVICE=='cuda' else 'cpu',
       torch=t.__version__,cuda=t.version.cuda,numpy=np.__version__,scipy=scipy.__version__,py=platform.python_version(),family=label)
    print(meta)
    old=None
    for b in range(counts(label)):
        with np.load(trainfile(label,b,'F16')) as src:
            q=int(src['q']);f=src['f']
        if q!=old:
            sync();start=time()
            sy=calibrated(q,f[::-1].copy() if label=='reverse' else f,dim(label));old=q
            sync();calib=time()-start
            print('empty',q,calib)
            (out/('machine%d.json'%q)).write_text(json.dumps(dict(**meta,setup=calib)))
        for method,size in arms(label,b):
            stem0=stem(b,method,size)
            path=out/(stem0+'.npz')
            if path.is_file():continue
            if DEVICE=='cuda':t.cuda.reset_peak_memory_stats()
            tr=fit(label,b,method,size,sy)
            peak=t.cuda.max_memory_allocated()/1e6 if DEVICE=='cuda' else 0
            start=time();tr.save(out/'transit.npz');(out/'transit.npz').replace(path)
            io=time()-start
            print('sealed',stem0,round(tr.wall,3),len(tr.log),tr.stop[0],'peakMB',int(peak),'io',round(io,4),flush=True)
            (out/(stem0+'.json')).write_text(json.dumps(dict(mb=peak,io=io)))
            del tr
    from package import archive
    archive(out.name)
if __name__=='__main__':series(sys.argv[1])

