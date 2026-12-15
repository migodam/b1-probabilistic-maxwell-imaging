"""Training-only. Each method produces physical raw callbacks of optimizer.Trial."""
from pathlib import Path
import sys,json,platform
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fit import calibrated
from optimizer import *
from contract import trainfile
A=ROOT/'vpd_evidence'
DEFAULT_PEAK=12.0
PEAKS=(0.,.25,.5,1.,1.5,3.,6.,12.)
ARMS={'phase':['Reverse','VPD','Frozen','Adaptive','Probe'],
      'primary':['VPD','Reverse','Frozen','Adaptive','Probe','Multi','Small','DBIM','Reset'],
      'currents':['SDBIM','VPD_CIE','CIE','CIE_Reset'],
      'bands':['VPD','Reverse','Frozen','Adaptive','Probe','Multi','DBIM','Hop']}
BATCHES=dict(phase=16,primary=3,currents=3,bands=6)
def packet(label,b):
    if label=='bands':return A/'obs_bands'/('b%02d.npz'%b)
    return trainfile('phase' if label=='phase' else 'primary',b,'F16')
def dims(label):return (6,6,30) if label=='phase' else (8,10,45)
def entry(label,b,m):return A/('fit_'+label)/('b%02d_%s.npz'%(b,m))
def cosine(a,b):
    return ((a.conj()*b).real.sum((-2,-1)) /
           (sq(a).sum((-2,-1))*sq(b).sum((-2,-1))).clamp_min(1e-60).sqrt())
def probe(st,U,h):
    T,L=D(st.T,h)
    P=st.W@L
    return cosine((P.mT@P)*st.sys.alpha,D(U,h)[0]-T)

class Matched(Task):
    def configure(self,method,st):
        self.method=method
        self.base=st.T if st is not None else None
        self.order=t.zeros(self.obs.shape[:2],device=DEVICE,dtype=t.int64)
        self.data={}
        if method=='Probe':
            scores=t.stack([probe(st,self.target.squeeze(2),h) for h in PEAKS],-1)
            self.peak=rt(PEAKS)[scores.amin(1).argmax(1)]
            self.data=dict(scores=scores,peak=self.peak)
    def start(self,h,tau,nf):
        if self.method=='Adaptive':
            self.pending=nf
            return
        if self.method=='Probe' and h:
            self.nf=self.sys.nf
            self.tau=0
            self.h=self.peak[:,None,None,None,None]*(h/12)
            self.goal=D(self.target,self.h)[0]
            ref=self.goal-D(self.blank,self.h)[0]
            self.scale=(sq(ref).flatten(2).sum(-1)*self.nf).clamp_min(1e-27).rsqrt()[:,:,None,None,None]
            return
        if self.method=='Frozen' and h:
            self.left=D(self.base,h)[1]
            self.right=D(self.target.squeeze(2),h)[1]
        super().start(h,tau,nf)
    def choose(self,st,j):
        val=probe(st,self.target.squeeze(2),0).masked_fill(self.order>0,-t.inf)
        self.order.scatter_(1,val.argmax(1,keepdim=True),j)
        super().start(0.,0.,self.sys.nf)
        self.scale=self.scale*((self.order>0)*np.sqrt(self.nf/j))[:,:,None,None,None]
        self.data['order']=self.order
    def reduced(self,st):
        if getattr(self,'pending',None):
            self.choose(st,self.pending)
            self.pending=None
        h=self.h
        frozen=self.method=='Frozen' and h
        if not frozen and not t.is_tensor(h):return super().reduced(st)
        scale=self.scale.squeeze(2)
        if frozen:
            E=self.left@(st.T-self.target.squeeze(2))@self.right
            P=st.W@self.left.mT
            V=st.W@self.right
        else:
            T,L=D(st.T,h.squeeze(2))
            P=V=st.W@L
            E=T-self.goal.squeeze(2)
        p=P.unflatten(-2,(-1,3))
        v=V.unflatten(-2,(-1,3))
        J=t.einsum('bfnki,bfnkj->bfnij',p,v)*(scale*self.sys.alpha).unsqueeze(2)
        J=J.movedim(2,-1).flatten(1,3)
        y=pair(E*scale)
        return t.cat((J.real,J.imag),1),t.cat((y.real,y.imag),1),st.error


def compute(label,b,m,system):
    n,k,cap=dims(label)
    sync();start=time()
    with np.load(packet(label,b)) as r:
        assert np.array_equal(r['f'][::-1] if m=='Reverse' else r['f'],system.f)
        s=r['S'];snr=r['snr']
    if m=='Reverse':s=s[:,::-1].copy()
    task=Matched(system,obs(s).unsqueeze(2))
    if m in ('SDBIM','VPD_CIE','CIE_Reset'):
        from subspace import run
        return run(m,task,snr,cap,start),{}
    tr=Trial(task,cap)
    tr.entered=start
    task.configure(m,tr.test(tr.x0) if m in ('Frozen','Probe') else None)
    cm=dict(VPD='Port',Small='Port',Frozen='Port',Probe='Port',Reverse='Hop',Adaptive='Hop',Reset='Port').get(m,m)
    if m=='Multi':
        tr.start()
        try:
            for j,v in enumerate((.025,.5,2.),1):
                tr.x0=t.full_like(tr.x0,v)
                first=len(tr.log)
                tr.gn('DBIM',[(0.,0.,system.nf,2*k)],TV(n,.0016))
                for row in range(first,len(tr.log)):
                    tr.log[row]=(j,*tr.log[row][1:])
        except TimeoutError:tr.stop=['timeout']*tr.count
        sync();tr.wall=time()-tr.t0
    else:
        tr.run(cm,steps=k,tv=.0016,peak={'Small':1.5,'Reset':0.}.get(m,DEFAULT_PEAK),snr=snr,auxsteps=480)
    return tr,task.data

def main(label,methods=None):
    out=entry(label,0,'tmp').parent
    out.mkdir(exist_ok=True,parents=True)
    print(label,DEVICE,flush=True)
    old=None
    for b in range(BATCHES[label]):
        with np.load(packet(label,b)) as r:q=int(r['q']);f=r['f']
        key=(q,tuple(f))
        if old!=key:
            sync();start=time()
            sys0=calibrated(q,f,dims(label)[0]);sr=System.__new__(System)
            sr.__dict__.update(sys0.__dict__)
            for tname in ['G','B','D','alpha']:setattr(sr,tname,getattr(sys0,tname).flip(1))
            sr.f=f[::-1].copy()
            old=key
            sync();setup=time()-start
        aa=methods or ARMS[label]
        for m in aa[b%len(aa):]+aa[:b%len(aa)]:
            path=entry(label,b,m)
            if path.exists():continue
            if DEVICE=='cuda':t.cuda.reset_peak_memory_stats()
            tr,data=compute(label,b,m,sr if m=='Reverse' else sys0)
            peak=t.cuda.max_memory_allocated()/1e6 if DEVICE=='cuda' else 0
            begin=time()
            tmp=path.with_name('writing.npz')
            tr.save(tmp)
            info=dict(device=t.cuda.get_device_name() if DEVICE=='cuda' else 'cpu',torch=t.__version__,numpy=np.__version__,
                      python=platform.python_version(),cuda=t.version.cuda,mb=peak,wall=tr.wall,setup=setup,
                      setup_group=[q,*f],io=time()-begin,**{s:v.cpu().tolist() for s,v in data.items()})
            path.with_suffix('.json').write_text(json.dumps(info))
            tmp.replace(path)
            print('sealed',label,b,m,len(tr.log),round(tr.wall,2),tr.stop[0],int(peak),flush=True)
            del tr,data
if __name__=='__main__':main(sys.argv[1],sys.argv[2:] or None)
