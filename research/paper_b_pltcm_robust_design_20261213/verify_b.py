"""Recompute the numerical witnesses, noise, powers, training residuals, images and validation waves."""
from common_b import *
from acquisition import noise,seedlist
from fit_b import loady,fitpath
import acquire
from collections import Counter
def certificates():
    from joint_bound import raw
    ans=[]
    for row in csvread(OUT/'joint/witness.csv'):
        ridge=int(row['prior'])
        a=np.load(OUT/'joint'/f'ridge_{ridge}.npz')
        X=a['X'];V=a['P']
        k=V.shape[1]
        val=k+max(0,ridge)*la.norm(X-X@V@V.T)**2
        ix=[]
        for f in h.FS:
            inp=dict(np.load(OUT/'joint'/f'input_{f}.npz'))
            T=np.vstack((inp['W'],X));T=T-T@V@V.T
            G=T@T.conj().T
            costs=[]
            for i in range(0,len(h.CODES),150):
                m=raw(f,inp,h.CODES[i:i+150])
                costs.extend(np.einsum('nca,nca->n',(m.reshape(-1,198)@G).reshape(m.shape),m.conj()).real)
            p=int(np.argmax(costs));ix.append(p)
            M=raw(f,inp,h.CODES[p:p+1])[0]
            direct=la.norm(M@T)**2
            assert abs(direct-costs[p])<2e-9
            val+=20*direct
        assert abs(float(row['bound'])-val)<1e-7 and int(val)==int(row['cap'])
        assert ix==list(map(int,row['max_codes'].split()))
        ans.append(val)
    print('All 26,244 actions per witness. Direct Gram maxima:',ans,flush=True)
def choices():
    assert len(csvread(OUT/'pool.csv'))==131
    assert sum(float(r['margin'])>0 for r in csvread(OUT/'pool.csv')[3:])==74
    tab=csvread(OUT/'balanced.csv');p=read(OUT/'picks.json')
    for k in ('D','E','PL3','PL4','TCM','separation'):assert max(tab,key=lambda r:float(r[k]))['id']==p[k]
    rp=read(OUT/'stress_picks.json');rob=csvread(OUT/'robust.csv')
    for k in ('worst_E','soft_D','hard_D'):assert max(rob,key=lambda r:float(r[k]))['id']==rp[k]
    assert len(tab)==len(rob)==17
    er=[]
    for r in tab+[read(OUT/'literal/metrics.json')]:
        name=r['id'];base=OUT/'literal' if name=='B031' else OUT/'high'/name
        if name!='B031':
            spec=np.load(base/'verify.npz')
            for col in ('empty','ball'):assert (spec[col]>=1).sum()==int(r['empty' if col=='empty' else 'rank'])
        for f in h.FS:
            item=getplan(name)[str(f)]
            w=np.array(item['weights'])
            assert w.min()>0 and abs(w.sum()-20)<1e-7 and not np.any(item['route'])
            z=np.load(base/f'{f}.npz')
            er.extend(10*np.log10((w@h.powers(z['z'],z['zb'],f,np.asarray(item['codes']))/20)/target[f]))
    assert max(map(abs,er))<1e-7
    print('18 matched layouts, maximum echo difference /dB',max(map(abs,er)),flush=True)
def network(z,f,plan,err=None):
    # Direct inverses at all twelve ports. No call to the generation routine.
    codes=np.array(plan[str(f)]['codes'])
    ids=np.full((20,12),2 if f<3.01 else (1 if f<3.4 else 0))
    ids[:,d.hidden]=codes
    b=h.components(f)[ids].copy()
    phase=np.ones((20,12),complex)
    if err is not None:
        t=err[np.arange(12),ids]
        b+=.1*b.real*t[:,:,0]
        phase=np.exp(1j*np.deg2rad(t[:,:,1]))
        gamma=(b-50)/(b+50)*phase
        b[:,d.hidden]=(50*(1+gamma)/(1-gamma))[:,d.hidden]
    b[:,d.active]+=50
    inv=np.linalg.inv(z+np.eye(12)*b[:,:,None])
    Q=np.eye(12)-100*inv
    q=Q[:,d.active][:,:,d.active]*phase[:,d.active,None]*phase[:,None,d.active]
    return q[:,h.U[0],h.U[1]]
def check_arrays():
    from score_b import design_list
    jobs=design_list()
    rows=csvread(OUT/'samples.csv')
    km={(r['arm'],r['key'],r['id']):r for r in rows}
    assert len(km)==len(rows)==8*sum(map(len,jobs.values()))
    extra={(r['arm'],r['key'],r['id']):r for r in csvread(OUT/'continued.csv')} if (OUT/'continued.csv').exists() else {}
    assert set(extra)=={k for k,r in km.items() if r['stop']=='limit'}
    models={f:assembled('S1',f) for f in (3.,3.6)}
    def test_wave(z,f):
        S=np.eye(12)-100*la.solve(z+np.eye(12)*(50+h.tune(f)),np.eye(12))
        if f==3.:S=S[np.ix_(d.hidden,d.hidden)]
        return S[np.triu_indices(len(S))]
    def predicted(x,f):
        a=models[f]
        return test_wave(v.wave(a,x.ravel())[0],f)-test_wave(a[0],f)
    @lru_cache(None)
    def truth(key):
        t,ids=acquire.truth('new' if key=='mc' else key)
        hold={}
        if key=='mc':
            t=t.reshape(8,8,2,8,2,8,2).mean((2,4,6))
            for f in models:hold[f]=[predicted(x,f) for x in t]
        else:
            for f in models:
                a=np.load(acquire.file('S1','main',key,f))
                hold[f]=[test_wave(z,f)-test_wave(a['blank'],f) for z in a['z']]
        return t,ids,hold
    delta=Counter()
    def check(k,a,b,lim=1.e-7):
        err=float(np.max(abs(np.asarray(a)-np.asarray(b))))
        assert err<lim,(k,err)
        delta[k]=max(delta[k],err)
    for key,names in jobs.items():
        full=key in ('new','confirm')
        t,ids,ref=truth(key if full else 'mc')
        eta=noise(key if full else 'new')
        for name in names:
            plan=getplan(name)
            base=OUT/'literal' if name=='B031' else OUT/'high'/name
            blank=[np.load(base/f'{f}.npz')['z'] for f in h.FS]
            wt=np.sqrt([plan[str(f)]['weights'] for f in h.FS])[:,:,None]
            waves=np.load(OUT/'reads'/f'{key}_{name}.npz')
            if full:
                src=[np.load(acquire.file(name,'main',key,f) if name in ('S1','S2') else OUT/'waves'/key/f'{name}_{f}.npz') for f in h.FS]
                for q in src:np.testing.assert_array_equal(q['id'],ids)
            for j,i in enumerate(ids):
                idx=(name,key,str(i));r=km[idx]
                y=loady(name,key,j)
                if full:
                    zlist=[(q['blank'],q['z'][j]) for q in src];elec=None
                else:
                    q=np.load(OUT/'stress'/key/name/f'{j+1:02d}.npz')
                    zlist=q['z'];elec=q['e']
                    assert float(q['gap'])>0 and float(q['res'])<1e-8
                s=np.asarray([network(z1,f,plan,elec)-network(z0,f,plan,elec) for f,(z0,z1) in zip(h.FS,zlist)])
                check('noise',y,s+eta[j]/wt,1e-9)
                for u in ([r,extra[idx]] if idx in extra else [r]):
                    a=np.load(fitpath(name,key,j,int(u['limit'])))
                    x=a['x'].reshape((8,)*3)
                    p=np.asarray([network(z1,f,plan)-network(z0,f,plan) for f,z1,z0 in zip(h.FS,a['z'],blank)])
                    check('raw',a['raw'],(p-y)*wt/.0004,2e-6)
                    check('training',la.norm(a['raw'])/40,float(u['training']))
                    assert len(a['hist'])==int(u['nfev']) and str(a['stop'])==u['stop']
                    hat=x
                    if full:
                        for axis in range(3):hat=hat.repeat(2,axis=axis)
                    obj=t[j];on=obj>=.3;pred=hat>=.3
                    for col,num in [('rel',la.norm(hat-obj)/la.norm(obj)),('inside',la.norm((hat-obj)[on])/la.norm(obj[on])),('bg_rms',np.mean((hat-obj)[~on]**2)**.5),('IoU',(pred&on).sum()/(pred|on).sum()),('volume',pred.sum()/on.sum())]:
                        check(col,num,float(u[col]))
                    for f,col in [(3.,'H'),(3.6,'O')]:
                        q=predicted(x,f)
                        if u is r:check('read',q,waves[col][j])
                        check(col,la.norm(q-ref[f][j])/la.norm(ref[f][j]),float(u[col]))
                    assert int(u['joint'])==int(float(u['H'])<=.1 and float(u['O'])<=.1 and float(u['rel'])<=.45 and float(u['IoU'])>=.65)
        print(key,len(names)*8,flush=True)
    print('Cross-check',len(km),'primary and',len(extra),'extensions. Max absolute differences',dict(delta))
if __name__=='__main__':
    t=d.clock()
    if '--arrays' not in sys.argv:choices();certificates()
    if '--witness' not in sys.argv:check_arrays()
    print(d.runtime(t))
