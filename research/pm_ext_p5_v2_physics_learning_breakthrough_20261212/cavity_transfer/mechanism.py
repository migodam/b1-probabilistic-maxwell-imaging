"""Independent post-seal checks of coherent training, projection, material and port response. No targets."""
from runtime import *
from scipy.special import expit
def norm(v):return float(np.linalg.norm(v))
def cosine(v,w):
    return float(v@w/max(norm(v)*norm(w),1.e-30))
def field(x,xyz):
    """Independent float64 evaluation from saved weights. No optimizer or target."""
    parts=[2*xyz]
    for q in (.5,1.,1.98,2.52):
        phase=2.*np.pi*q*xyz
        parts.extend([np.cos(phase)/np.sqrt(max(1.,q)),np.sin(phase)/np.sqrt(max(1.,q))])
    h=np.concatenate(parts,1)
    shapes=[(27,48),(48,),(48,48),(48,),(48,1),(1,)]
    sizes=[np.prod(z) for z in shapes]
    assert sum(sizes)==x['field_weights'].size==3745
    W1,b1,W2,b2,W3,b3=[v.reshape(z) for v,z in zip(np.split(x['field_weights'].astype(float),np.cumsum(sizes)[:-1]),shapes)]
    v=h@W1+b1
    g=v*expit(v)
    z=g@W2+b2
    return ((g+z*expit(z))@W3+b3).ravel()*float(x['field_scale'])

def matrices(data):
    """Independent reconstruction with complex arithmetic, explicit projection and Gram matrices."""
    G={}
    for name,J in data.items():
        n,r,d=J.shape
        A=(J@(np.eye(8)-np.ones((8,8))/8.)).reshape(n,-1)
        trace=np.linalg.norm(A)**2
        K=A/np.sqrt(trace) if trace>0. else np.zeros_like(A)
        B=np.real(K.conj().T@K)
        I=np.zeros_like(B)
        for b in range(r):
            ix=slice(8*b,8*b+8)
            I[ix,ix]=B[ix,ix]
        assert abs(np.trace(B)-np.trace(I))<1.e-12
        if trace>0.:assert abs(np.trace(B)-1.)<1.e-12
        assert abs(np.sum(B*I)-np.sum(I*I))<1.e-12
        G[name]=(trace,K,B,I)
    return G

def normed(e,v):
    return norm(e-v)/max(norm(v),1.e-18)

def energy(gram,e):
    """Scalar normalized full and block energies in the scale of the training output."""
    t,k,B,I=gram
    v=e.ravel()
    c=norm(k@v)**2
    h=float(v@I@v)
    assert abs(c-v@B@v)<1.e-11
    return c,h

def path(x,arm,gram,w,f,fine,m,rows,ctx):
    t,k,B,I=gram
    p=np.asarray(x['metric_path'],float)
    e=np.asarray(x['metric_error'],float).reshape(len(p),-1)
    a=np.asarray(x['metric_coarse'],float)
    mse=(a*a)@w
    full=np.sum(abs(e@k.T)**2,axis=1)
    blocks=np.zeros(len(p))
    q=e.reshape(len(p),-1,8)
    for b in range(q.shape[1]):blocks+=np.sum(abs(q[:,b]@k[:,8*b:8*b+8].T)**2,axis=1)
    expected=np.stack([mse,full,blocks,mse+(full if arm=='B' else blocks)],axis=1)
    err=abs(expected-p)
    assert err.max()<2.e-5
    for j in range(len(p)):
        rows.append(dict(**ctx,iteration=j,point=mse[j],coherent=full[j],local=blocks[j],loss=expected[j,-1],
                         cross=full[j]-blocks[j],max_gap=err[j].max()))
    mat=B if arm=='B' else I
    last=e[-1];grad=2.*(mat@last)
    rel=normed(x['metric_grad'].ravel(),grad)
    # Analytic test by central differences, in output space. No learned parameters are updated.
    d=np.cos(np.arange(len(last))*np.sqrt(3.)+1.)
    d/=max(norm(d),1.e-30);h=1.e-4
    def fn(z):return energy(gram,z)[0 if arm=='B' else 1]
    finite=(fn(last+h*d)-fn(last-h*d))/(2*h)
    adj=float(grad@d)
    tau=abs(float(x['metric_trace'])-float(t))/max(float(t),1.e-30)
    assert tau<1.e-7 and rel<1.e-4 and abs(finite-adj)<1.e-8
    coarse_error=np.max(abs(a[-1]-f))
    fine_error=np.max(abs(last-fine.ravel()))
    assert max(coarse_error,fine_error)<1.e-4
    return dict(**ctx,trace=t,trace_error=tau,loss_gap=err.max(),loss0_gap=err[:,0].max(),
                full_gap=err[:,1].max(),block_gap=err[:,2].max(),coarse_max=coarse_error,
                fine_max=fine_error,grad_rel=rel,grad_norm=norm(grad),analytic=adj,fd=finite,fd_gap=abs(finite-adj))

def run():
    start=clock()
    receipt=read_json(OUTPUT/'seal.json')
    assert receipt['prediction_seal'] and receipt['lock']==spec()
    arms=receipt['arms']
    p=read_npz(OUTPUT/'predictions.npz')
    m0=read_npz(OUTPUT/'materials.npz')
    jac=read_npz(OUTPUT/'metric_tangent.npz')
    dual=read_npz(OUTPUT/'double.npz')
    neural=[];rows=[];steps=[];spectra=[];transfer=[]
    side=(np.arange(6)+.5)/6-.5
    xyz6=np.stack(np.meshgrid(side,side,side,indexing='ij'),axis=-1).reshape(-1,3)
    bands=('fit','h1','h2')
    for i,obj in enumerate(OBJECTS):
        ctx=dict(object_id=obj,panel=group(i))
        m=p['x'][i,0].ravel()
        u0=full(m)
        s=max(.05,np.max(m))
        idx=GROUP[(m>0.)&(m<4.)]
        w=dual['chi_diag'][i]
        w=np.clip(np.sqrt(w/max(w.mean(),1.e-18)),.25,4.)*(1.+2.*m/s)
        w/=w.sum()
        tangents={key:jac[key+'_'+str(i)] for key in bands}
        G=matrices(tangents)
        trace,K,B,I=G['fit']
        for key in bands:
            tg,kg,V,L=G[key]
            den=lambda a:max(norm(a),1.e-30)
            sim=lambda a,b:float(np.sum(a*b)/(den(a)*den(b)))
            spectra.append(dict(**ctx,band=key,movable=len(idx),coordinates=7*len(idx),trace=tg,
                coherence=norm(V-L)/den(V),effective_rank=1./den(V)**2,local_rank=1./den(L)**2,
                overlap=sim(B,V),local_overlap=sim(I,V),off_overlap=sim(B-I,V-L),
                diag_agreement=np.max(abs(np.diag(V)-np.diag(L))),trace_gap=np.trace(V-L)))
        for j,arm in enumerate(arms):
            tag=dict(**ctx,arm=arm)
            x=read_npz(OUTPUT/f'{obj}_{arm}.npz')
            assert np.array_equal(x['m0'],m)
            rel=normed(x['chi_diag'],dual['chi_diag'][i])
            assert rel<1.e-7
            raw=x['raw_guide'];h=x['guide'];v=x['u']
            error=0.;point=0.;represented=arm in ('N','B','I')
            net=raw.copy()
            if represented:
                net=field(x,XYZ.reshape(-1,3))
                f=(field(x,xyz6)-m)/s
                point=float(w@(f*f))
                error=np.max(abs(np.clip(net,0.,4.)-raw))
                assert error<1.e-4
                if arm in ('B','I'):
                    neural.append(path(x,arm,G['fit'],w,f,(net-u0)[idx]/s,m,steps,tag))
            states={'network':net,'clipped':raw,'guide':h,'final':v}
            row=dict(**tag,has_network=represented,point=point,scale=s,field_max=error,curvature_rel=rel,
                     raw_to_box=norm(raw-net),projection=norm(h-raw),move=norm(v-u0),guide_norm=norm(h-u0))
            for state,z in states.items():
                e=(z-u0)[idx]/s
                a,b=energy(G['fit'],e)
                row[state+'_coherent']=a
                row[state+'_local']=b
                row[state+'_cross']=a-b
                row[state+'_ratio']=a/b if b>1.e-25 else 0.
            rows.append(row)
            for key in bands:
                t,k,M,L=G[key]
                wave=dual[key][i,j]-dual[key][i,0]
                sig=sigma() if key=='fit' else HOLDOUT_SIGMA
                change=wave/(sig*np.sqrt(2.))
                size=wave.size
                d=lambda z:norm(z)/np.sqrt(2.*size)
                projected={}
                for name,z in states.items():
                    e=(z-u0)[idx]
                    Z=k@e.ravel()*np.sqrt(t)
                    projected[name]=d(Z)
                # Final increment is already admissible, so no projector is needed.
                J=tangents[key].reshape(size,-1)
                pred=J@(v-u0)[idx].ravel()/np.sqrt(2.)
                signed=np.vdot(change,pred).real/max(norm(change)*norm(pred),1.e-20)
                assert abs(projected['final']-rms(pred))<1.e-8
                transfer.append(dict(**tag,band=key,**projected,true_move=rms(change),
                    remainder=rms(change-pred),cosine=signed,complex_n=size))
        print('metric replay',obj,flush=True)
    for name,records in [('training_steps',steps),('independent',neural),('metric_geometry',spectra),
                           ('mechanism',rows),('propagation',transfer)]:
        save_csv(BASE/(name+'.csv'),records)
    summary=dict(objects=ND,states=len(rows),steps=len(steps),terminal=len(neural),
                  **{'max_'+k:max(z[k] for z in neural) for k in ['loss_gap','grad_rel','fd_gap','trace_error','fine_max','coarse_max']},
                  field_max=max(z['field_max'] for z in rows),curve_max=max(z['curvature_rel'] for z in rows),
                  elapsed_s=clock()-start)
    write_json(BASE/'mechanism.json',as_json(summary))
    print(summary)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
