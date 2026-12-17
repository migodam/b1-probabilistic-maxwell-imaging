"""One projected physical recheck from a fixed VPD endpoint. No truth/held data access."""
from family import *
from cross_haar import IDs,filename
dest=scratch.parent/'step';dest.mkdir(exist_ok=True)
def calc(todo):
    stamp=time.perf_counter()
    units=[PEC(20,300.,np.array([v])) for v in [*training(2)[1],fld.fc*1.318]]
    setup=time.perf_counter()-stamp
    with t.no_grad():
        for a in todo:
            before=time.perf_counter();cpu=time.process_time()
            path=scratch.parent/'sampler'/f'{a}_VPD_last.npz'
            z=load(path);x=z['x'];G=z['G'];pol={k:(np.array(p),np.array(c)) for k,p,c in json.loads(str(z['policy']))}
            src=load(filename(a,'VPD','last'));assert np.array_equal(src['x'],x)
            A=src['A'];y=src['y'].ravel()
            k=next(r for r in read('long_choices') if r['which']=='last' and int(r['a'])==a and r['method']=='VPD')
            base=load(W/'sealed'/(k['point']+'.npz'));assert np.array_equal(x,base['x'])
            O,_=training(a);den=norm(O-base['blank'][:,:16]);raw0=norm(base['T'][:,:16]-O)/den
            p,C=pol['strataNorm']
            choice=np.random.default_rng(20261218+a).choice(len(p),p=p)
            c1=G[:3].sum(0);c2=G[3:].sum(0)
            proposals=dict(all=G.sum(0),PCGrad=pol['PCGrad'][1][0]@G,
                         balance=c1/norm(c1)+c2/norm(c2),strataNorm=C[choice]@G)
            seedsec=time.perf_counter()-before;seedcpu=time.process_time()-cpu
            start=[None]*7
            done=[]
            for method,g in proposals.items():
                key=dest/f'{a}_{method}.npz'
                stamp=time.perf_counter();cpu=time.process_time()
                trials=np.r_[2.**-np.arange(24),0.]
                X=(x[None]-trials[:,None]*g*(.10*np.sqrt(x.size)/norm(g))).clip(0.,12.)
                pred=norm((X-x)@A.T+y,axis=1)**2
                ix=int(pred.argmin());q=X[ix]
                duplicate=next((v for v in done if np.array_equal(v[0],q)),None)
                if duplicate is None:
                    T=[];b=[];err=0.
                    for i,sy in enumerate(units):
                        u=field(sy,rt(q),start=start[i],limit=12)
                        start[i]=u.W
                        T.append(u.all_T[0].cpu().numpy());b.append(sy.D[0,:,:16].cpu().numpy());err=max(err,u.err)
                    T=np.stack(T);b=np.stack(b)
                    done.append((q,T,b,err))
                else:_,T,b,err=duplicate
                raw=norm(T[:6,:16]-O)/den
                phi=norm(pack(T[:6,:16]-O)*np.sqrt(src['w'])[:,None])**2
                take=int(raw<raw0 and phi<y@y and trials[ix]>0.)
                info=dict(a=a,method=method,point=k['point'],prob=float(p[choice]) if method=='strataNorm' else 1.,
                    freqs='-'.join(str(u+1) for u in np.nonzero(C[choice])[0]) if method=='strataNorm' else 'all',
                    trial=ix,rms=norm(q-x)/np.sqrt(len(x)),raw0=raw0,raw=raw,phi0=float(y@y),pred=float(pred[ix]),phi=phi,
                    accepted=take,err=err,seconds=time.perf_counter()-stamp,cpu=time.process_time()-cpu,
                    shared_setup=setup,load=seedsec,load_cpu=seedcpu,duplicate=int(duplicate is not None))
                setup=seedsec=seedcpu=0.
                np.savez(key,x=q,T=T,blank=b,meta=json.dumps(info))
                print(a,method,'raw %.7f phi %.8g take %d sec %.2f'%(raw,phi,take,info['seconds']),flush=True)
            del A,src
if __name__=='__main__':calc(IDs[int(sys.argv[1])::int(sys.argv[2])])
