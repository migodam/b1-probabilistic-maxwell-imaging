"""Only after every method in the corresponding cohort has sealed predictions."""
from optimizer import *
from contract import *
from package import archive
from objects3 import score,metadata,project
from fit import prepare
import json
def fields(sys,x):
    st=State(sys,x,2)
    assert float(st.error.max())<1.e-7
    return (sys.D[...,:,:M]+sys.B.mT@(st.X*st.W)).cpu().numpy(),st.error.cpu().numpy()
def ratios(T,r,seed,snr,tag=''):
    out={}
    for k,ix in [('H1',(slice(None,-1),slice(M,None))),('H2',(-1,slice(M)))]:
        d=r['T'][ix];z=r['T0'][ix];v=T[ix]
        a=noise(d,z,snr,seed+int(k[-1])*313)
        out[tag+k]=norm(v-d)/norm(d-z)
        out[tag+k+'_noisy']=norm(v-a)/norm(a-z)
        out[tag+k+'_total']=norm(GAIN*(v-d))/norm(cal(d) if k=='H2' else GAIN*d)
        out[tag+k+'_denom']=norm(GAIN*(d-z))
    return out
def passed(r):
    return int(r['H1']<.3 and r['H2']<.3 and r['fine_rel']<.5 and r['fine_iou']>.5)
def stats(u,T,r,item):
    i,q,e,s=item
    z=score(u,r['x'])
    p=z.pop('peak')
    z.update(ratios(T,r,887766+i,s),peak_est=p)
    z['waves']=int(z['H1']<.3 and z['H2']<.3)
    z['passed']=passed(z)
    z['projected']=int(z['waves'] and z['rel']<.5 and z['iou']>.5)
    z['full_clean']=norm(T[:-1,:M]-r['T'][:-1,:M])/norm(r['T'][:-1,:M]-r['T0'][:-1,:M])
    return z
def audit(label):
    src=ROOT/('fit_'+label);dest=ROOT/('grade_'+label)
    trial='phase' if label=='phase' else 'primary'
    n=dim(label)
    for b in range(counts(label)):
        assert all((src/(stem(b,m,s)+'.npz')).is_file() for m,s in arms(label,b))
    old=None;results=[];history=[];timing=[];direction=[];begin=time()
    for b,(q,items) in enumerate(specimens(label)):
        vault=[dict(np.load(ROOT/trial/(basename(*item)+'.npz'))) for item in items]
        f=vault[0]['f']
        if old!=q:
            cores=build(n,q,f=f)
            sy=System([cores],f);old=q
            train=System([cores[:-1]],f[:-1])
        if label=='primary':direction+=angles(sy,vault,b,n)
        for meth,size in arms(label,b):
            name=stem(b,meth,size)
            r=dict(np.load(src/(name+'.npz')))
            filemeta=json.loads((src/(name+'.json')).read_text())
            clocks=r['clock'][:,-1];cap=float(r['cap'])
            steps=r['clock'][:,:2].astype(int)
            assert (np.diff(clocks)>=0).all() and np.all(r['error']<=1e-7)
            inds=np.argmin(r['raw'][clocks<=cap],axis=0)
            np.testing.assert_array_equal(inds,r['idx'])
            indices=np.arange(len(items))
            np.testing.assert_array_equal(r['states'][inds,indices],r['x'])
            task=prepare(train,np.load(trainfile(label,b,size))['S'],size)
            a=State(train,rt(r['x']),2);train0=task.raw(a)[0].cpu().numpy()
            np.testing.assert_allclose(train0,r['train'],atol=3e-6,rtol=5e-6)
            del a
            signals={}
            keys=[.5,1.,2.,3.,5.,8.,12.,16.,20.,25.,30.,35.,40.,45.] if label=='primary' else [cap]
            rows=[]
            for budget in keys:
                sel=clocks<=budget
                if not sel.any():continue
                ix=np.argmin(r['raw'][sel],axis=0)
                if tuple(ix) not in signals:
                    x=r['states'][ix,indices]
                    Ts,err=fields(sy,rt(x))
                    signals[tuple(ix)]=[dict(stats(x[j],Ts[j],v,item),audit_res=err[j]) for j,(item,v) in enumerate(zip(items,vault))]
                for j,(item,v) in enumerate(zip(items,vault)):
                    i,q,e,s=item
                    k=ix[j]
                    entry=dict(family=metadata(i)['family'],method=meth,layout=size,batch=b,row=j,obj=i,q=q,eps=e,snr=s,
                      id=oid(label,b,j,'A20' if size=='Join' else size),budget=budget,chosen=k,time_best=clocks[k],
                      stage=steps[k,0],step=steps[k,1],completed=int(sel.sum()),train=r['raw'][k,j],**signals[tuple(ix)][j])
                    if label=='primary':history.append(entry)
                    if budget==cap:
                        entry=dict(entry,wall=float(r['wall']),endstage=steps[-1,0],endstep=steps[-1,1],
                            stop=r['stop'][j],max_res=r['error'][:,j].max(),replay=train0[j])
                        results.append(entry)
            timing.append(dict(batch=b,q=q,method=meth,layout=size,cap=cap,wall=float(r['wall']),
                 n=len(items),calls=len(clocks),in_time=int(sum(clocks<=cap)),last_stage=steps[-1,0],last_step=steps[-1,1],
                 max_res=r['error'].max(),overshoot=max(0,clocks[-1]-cap),**filemeta))
            print('graded',name,'%0.2fs'%(time()-begin),flush=True)
        for name,rows in [('results',results),('prefix',history),('timing',timing),('angles',direction)]:
            if rows:save_csv(dest/(name+'.csv'),rows)
    archive(dest.name)
def angles(sy,rows,b,n):
    S=np.load(trainfile('primary',b,'F16'))['S']
    goal=(S-ZERO*np.eye(M))/GAIN
    x0=.025
    st=State(sy,rt(np.full((1,n**3),x0)),2)
    Ti=st.T[0,:-1].cpu().numpy()
    blank=sy.D[0,:-1,:M,:M].cpu().numpy()
    W=st.W[0,:-1].cpu().numpy()
    out=[]
    def cos(a,b):return np.vdot(a,b).real/(norm(a)*norm(b))
    def L(z,h):return np.linalg.inv(np.eye(M)-1j*h*z)
    for j,r in enumerate(rows):
        dx=project(r['x'],n).ravel()-x0
        a=loss(sy.f[:-1])[:,None,None]
        for noisy,U in [(1,(goal[j]+goal[j].transpose(0,2,1))/2),(0,r['T'][:-1,:M])]:
            for h in [0.,.5,1.5,3.,6.,12.,20.,48.]:
                left=L(Ti,h)
                E=L(U,h)@U-left@Ti
                diff=L(U,h)@U-L(blank,h)@blank
                Z=W@left
                J=(Z[:,:,:,None]*Z[:,:,None,:]).reshape(len(Z),n**3,3,M,M).sum(2)*a[:,None]
                d=(J*dx[None,:,None,None]).sum(1)
                g=np.einsum('fnij,fij->fn',J,E.conj()).real
                weights=1./norm(diff,axis=(1,2))
                for fi in list(range(len(E)))+[-1,-2]:
                    w=weights if fi==-1 else np.ones(len(E)) if fi==-2 else np.eye(len(E))[fi]
                    u=d*w[:,None,None];e=E*w[:,None,None];p=g.T@(w*w)
                    np.testing.assert_allclose(p@dx,np.vdot(u,e).real,rtol=1e-8,atol=1e-10)
                    out.append(dict(obj=int(r['idx']),eps=int(r['peak']),noisy=noisy,h=h,fi=fi,
                            tone=sy.f[fi]/fc if fi>=0 else fi,tangent=cos(u,e),gradient=cos(p,dx),
                            slope=(p@dx)/norm(e)**2,rem=norm(u-e)/norm(e),Jdx=norm(u),residual=norm(e)))
    return out
if __name__=='__main__':audit(sys.argv[1])

