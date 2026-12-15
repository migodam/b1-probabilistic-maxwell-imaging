"""Common readout and 26,244-action bounds for independent discrete Maxwell operators."""
from study import *
import joint_bound as jb
from functools import lru_cache
AMP=.1*np.sqrt(512)
FOUR=h.FS
EM=WORK/'em'
STORE=WORK/'spectra'
STORE.mkdir(exist_ok=True)
def fieldpath(n,level,f,bg):
    return EM/f'{n}_{level}_{round(1000*f)}_{bg}.npz'
def oned(n,level,f):
    out={}
    if level=='RWG':
        m=model(n,f)
        for idx,bg in enumerate(('empty','sphere')):
            x=d.ball(8) if idx else np.zeros(512)
            z,e,_=v.wave(m,x)
            E=e.reshape(-1,3,12)
            dz=-m[-1]*np.einsum('vki,vkj->vij',E,E,optimize=True)
            dg=np.load(HOME/'locked'/f'deriv_{f}.npz')['dg'][idx] if n=='S1' else None
            out[bg]=dict(z=z,dz=dz,dg=dg)
            i=h.block(z,cfg(n,f))[1]
            err=d.rel(jac(dz,i),d.jac(e,i,m[-1]))
            assert err<1e-10
    else:
        for bg in ('empty','sphere'):
            with np.load(fieldpath(n,level,f,bg)) as inp:
                out[bg]={k:inp[k] for k in ('z','dz','dg')}
            assert out[bg]['dz'].shape==(512,12,12)
            assert out[bg]['dg'].shape==(48,12,12)
    return out
def jac(dz,i):
    # Independent expression for the upper triangle of the active derivative.
    x=np.einsum('ija,pjk->ipak',i,dz,optimize=True)
    return (.5*np.einsum('ipak,ikb->iabp',x,i,optimize=True))[:,h.U[0],h.U[1]].reshape(-1,512)
def inputs(fields,bg):
    a=fields[bg];b=fields['empty']
    return dict(z=a['z'],z0=b['z'],W=.5*AMP/h.SIG*a['dz'][:,jb.S,jb.T].T,dz=np.stack([b['dg'],a['dg']]))
def curves(A):
    odd=A.reshape(len(A),64,8)
    odd=((odd[:,:,:4]-odd[:,:,7:3:-1])/np.sqrt(2)).reshape(len(A),256)
    s=la.svdvals(A);o=la.svdvals(odd)
    return dict(rank=int(sum(s>=1)),odd=int(sum(o>=1)),D=np.log1p(s*s).sum(),E27=la.svdvals(A@cb.basis(8))[-1],
                norm=la.norm(s),odd_norm=la.norm(o),s1=s[0],s45=s[44],s53=s[52],s70=s[69]),s,o
def calc(n,level,version):
    start=d.clock()
    details=[];fixed=[];sp=[];mat={}
    mats={bg:[] for bg in ('sphere','empty')};unc=[];ivals=[];ports=[];active=[]
    for it,f in enumerate(FOUR):
        data=oned(n,level,f)
        c=cfg(n,f,version)
        code,route,w=plan(n,f,version)
        p=w@h.powers(data['empty']['z'],data['sphere']['z'],f,code,route)/w.sum()
        ref=cb.target[f]
        details.append(dict(solver=level,layout=n,schedule=version,GHz=f,primary=p[0],secondary=p[1],
                            first_dB=10*np.log10(p[0]/ref[0]),sphere_dB=10*np.log10(p[1]/ref[1])))
        port=[];act=[]
        for bg in ('empty','sphere'):
            z=data[bg]['z']
            si,i=h.block(z,c)
            J=jac(data[bg]['dz'],i)*(AMP/h.SIG)*np.repeat(np.sqrt(w),10)[:,None]
            mats[bg].append(J)
            port.append(h.read(z,f));act.append(si)
            if bg=='sphere' and (n=='S1' or level!='RWG'):
                inp=inputs(data,bg)
                M=jb.raw(f,inp,code)*np.sqrt(w)[:,None,None]
                err=d.rel(M[:,:,:78].reshape(-1,78)@inp['W'],J)
                assert err<2e-7,err
                unc.append(M[:,:,78:].reshape(-1,120))
                ivals.append(err)
        ports.append(port);active.append(act)
    if unc:B=d.real(np.vstack(unc))
    elif version=='original':B=np.load(HOME/'locked'/f'original_{n}.npz')['matrix']
    else:B=np.load(WORK/'nominal'/(label(n)+'.npz'))['B']
    if level=='RWG' and n=='S1' and version=='plan':
        e=d.rel(B,np.load(WORK/'nominal/S1.npz')['B'])
        assert e<2e-7,e
    else:e=None
    u,b,_=la.svd(B,full_matrices=False)
    mat.update(S=np.asarray(ports),active=np.asarray(active),B=B,b=b,max_mix_error=max(ivals,default=0.),err_archive=-1 if e is None else e)
    for bg,xx in mats.items():
        A=d.real(np.vstack(xx))
        for rule in (('known','removed','soft') if bg=='sphere' and version=='plan' else ('known',)):
            J=A
            if rule!='known':
                factors=(b>b[0]*1e-6) if rule=='removed' else (1.-1./np.sqrt(1.+b*b/3.))
                J=A-(u*factors)@(u.T@A)
            metrics,s,o=curves(J)
            names=dict(solver=level,layout=n,schedule=version,background=bg,assembly=rule)
            fixed.append({**names,**metrics,'tol_rank':int(sum(b>b[0]*1e-6)) if bg=='sphere' else 0})
            if rule=='known':mat.update({bg:A, bg+'_total':s,bg+'_odd':o})
            for mode,y in [('total',s),('odd',o)]:
                sp.extend(dict(**names,mode=mode,index=k+1,sigma=float(vv)) for k,vv in enumerate(y))
    safe(STORE/f'{level}_{label(n)}_{version}.npz',**mat,**d.runtime(start))
    return fixed,sp,details
def dataset(n,level,ver):
    return dict(np.load(STORE/f'{level}_{label(n)}_{ver}.npz'))
def comparisons(levels):
    rows=[]
    cache={}
    def sv(Y,key):
        if key not in cache:
            o=Y.reshape(len(Y),64,8)
            cache[key]=(la.svdvals(Y),la.svdvals(((o[:,:,:4]-o[:,:,7:3:-1])/np.sqrt(2)).reshape(len(Y),256)))
        return cache[key]
    for i,lev in enumerate(levels):
        if lev=='RWG':continue
        for n in ('S1','S2'):
            for v in ('plan','original'):
                a=dataset(n,lev,v)
                refs={'L1':[], 'L2':['L1'], 'L3':['L2'], 'L2p':['L2'], 'L4':['L2p','L3'],
                      'L2r':['L2p'],'C2r':['C2','L2r'],'C1':['L1'], 'C2':['C1','L2'], 'C3':['C2','L3']}
                for ref in ['RWG']+[k for k in refs.get(lev,[]) if k in levels]:
                    r=dataset(n,ref,v)
                    for bg,idx in [('empty',0),('sphere',1)]:
                        for k,f in enumerate([*FOUR,'all']):
                            sl=slice(None) if k==4 else slice(k,k+1)
                            uu=np.arange(800).reshape(4,200)[sl].ravel()
                            rr=np.r_[uu,800+uu]
                            X=a[bg][rr];Y=r[bg][rr]
                            # Singular vectors may rotate or change sign. Compare the
                            # ordered singular values and the full real Jacobians.
                            u,o=sv(X,(lev,n,v,bg,f));t,p=sv(Y,(ref,n,v,bg,f))
                            def delta(y):return y['active'][sl,1]-y['active'][sl,0]
                            rows.append(dict(layout=n,solver=lev,reference=ref,schedule=v,background=bg,GHz=f,
                               S12=d.rel(a['S'][sl,idx],r['S'][sl,idx]),S4=d.rel(a['active'][sl,idx],r['active'][sl,idx]),
                               differential=d.rel(delta(a),delta(r)),jacobian=d.rel(X,Y),spectrum=d.rel(u,t),
                               odd_absolute=la.norm(o-p),odd_relative=d.rel(o,p) if n!='S1' else '',
                               rank=int(sum(u>=1)),odd=int(sum(o>=1)),reference_rank=int(sum(t>=1)),reference_odd=int(sum(p>=1))))
    return rows
def refresh(levels):
    for level in levels:
        base=STORE/(level+'_results.json')
        if not base.exists():
            agg=[[],[],[]]
            for n in (LAYOUTS if level=='RWG' else ['S1','S2']):
                for ver in (('plan','original') if n in ('S1','S2') else ['plan']):
                    q=calc(n,level,ver)
                    print(level,n,ver,[(w['background'],w['assembly'],w['rank'],w['odd']) for w in q[0]],flush=True)
                    for i,row in enumerate(q):agg[i].extend(row)
            d.dump(base,agg)
    groups=[read(STORE/(l+'_results.json')) for l in levels]
    for k,name in enumerate(('metrics','singular_values','echo')):
        record(name+'.csv',[row for a in groups for row in a[k]])
    if len(levels)>1:record('discrepancies.csv',comparisons(levels))
if __name__=='__main__':refresh(['RWG',*sys.argv[1:]])
