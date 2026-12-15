"""Re-score archived RF predictions, check independent algebra, and retain measurement costs."""
from rfcore import *
from fixed_lc import lc,snorm
from certificate import bound
import access
def audit():
    results=[]
    def check(key,actual,record,rtol=1e-8):
        d=abs(float(actual)-float(record))
        if not np.isfinite(d) or d>rtol*max(1.,abs(float(record))):raise ValueError((key,d,actual,record))
        results.append(d)
    counts={}
    costs=[]
    for file in ['minimum','lc','new','drift','speed','access','projected','dense_monitor','hybrid_field']:
        records=read(file+'.csv')
        costs.append(dict(table=file,rows=len(records),cpu_sum=sum(float(r['cpu']) for r in records),wall_sum=sum(float(r['wall']) for r in records),
                           median_wall=np.median([float(r['wall']) for r in records])))
        for r in records:
            name=r['id']+'.npz'
            if file in ('access','projected','dense_monitor'):
                prefix={'access':'','projected':'project_','dense_monitor':'dense_'}[file]
                d=unpack(D/'truth'/name);a=unpack(D/'pred'/(prefix+name));x=unpack(D/'legal'/name)
                m=r['method'];q=a[m]
                check(name,err(q,d['S']),r['S_pct'])
                ref=d['hold'];H=access.model(q,x['check'],False)
                check(name,100*np.linalg.norm(H-ref)/np.linalg.norm(ref),r['wave_pct'])
                if file!='access':assert np.linalg.norm(q,2)<1.00000001
                continue
            z=unpack(D/'pred'/(('speed_' if file=='speed' else '')+name))
            if file=='hybrid_field':
                d=unpack(D/'em3d'/'truth'/(r['parent']+'.npz'))
                check(name,err(z['U'],cy(d['bare'])),r['U_pct'])
                for hold in ('hold_p','hold_q'):check(name,err(z[hold],d[hold]),r[hold+'_pct'])
                continue
            if file=='new':
                d=unpack(D/'truth'/name);m=r['method']
                metrics=scores(z[m],d['dy'],z[m+'_h'],d['held'])
                check(name,np.sum(z['issue']),r['four_used'])
            else:
                d=unpack(D/'truth'/(r['key']+'.npz'))
                if file in ('minimum','lc'):
                    metrics=scores(z['pred'],d['dy'],z['held'],d['test'])
                else:
                    y,h=z[r['method']] if file=='drift' else (z['U'],z['h'])
                    metrics=scores(y,d['q'],h,d['hold'])
            for key,val in metrics.items():check(name,val,r[key])
        counts[file]=len(records)
    write('times.csv',costs)
    # Numeric tests of the inverse-wave formula and branch assignment using exact, held-back inputs.
    rows=[]
    for key in KEYS:
        for label in ['fixed','band']:
            f=f'lc_{key}_{label}_1.npz';obs=unpack(D/'legal'/f);m=unpack(D/'pred'/f)
            ref=unpack(D/'legal'/f.replace('_1.npz','_0.npz'))
            y,v=lc(obs['s']);M=unpack(D/'pred'/f.replace('_1.npz','_0.npz'))['M']
            E0=blocks(M)[-1];b=inv(ref['w'][:,1:]-ref['w'][:,:1])
            G=-4*.58*(b[:,0]-b[:,1]);T0=2*b[:,1]-b[:,0]
            delta=1j*(obs['s']-1/obs['s'])
            xx=2*.95*(.95+.47*delta[:,None,None])/.47*(b[:,2]-T0+G/(2*.95))
            xp=E0@v[:,:,None]
            assert np.max(norm(G-E0@t(E0)))<1.e-8
            assert np.max(norm(xx-xp@t(xp)))<1.e-8
            H=np.stack([v,v[:,::-1]*[-1,1]],2)
            orientation=(np.sum((blocks(m['other'])[-1]@H).conj()*(E0@H),axis=1).real).prod(axis=1)
            for eps in [4.e-4,6.e-4]:
                _,ok,_,_=bound(m['other'],y,obs['w'],obs['s'],eps)
                ne=np.linalg.norm(sym(ref['w']-obs['w']),ord=2,axis=(-2,-1)).max(axis=1)
                assert not np.any(ok&((orientation>=0)|(ne>eps)))
                rows.append(dict(key=key,label=label,epsilon=eps,certified=int(sum(ok)),true_noise_max=ne.max(),
                         released_wrong=int(sum(ok&(orientation>=0))),gram_max=norm(G-E0@t(E0)).max(),
                         rank_max=norm(xx-xp@t(xp)).max()))
    write('branch_audit.csv',rows)
    x=unpack(D/'truth'/'c3_twin.npz')
    assert norm(x['Z1']-x['Z2']).max()<1e-12 and err(x['S2'],x['S'])>10
    # Reciprocal model and analytic Jacobian. Linked hidden signs affect coupled configurations.
    S=x['S'];L=x['L'];Z,J=access.model(S,L,True,True)
    r=np.random.default_rng(1345);d=sym(r.standard_normal((16,16))+1j*r.standard_normal((16,16)))
    dx=(access.model(S+1.e-6*d,L)-access.model(S-1.e-6*d,L))[:,access.u,access.v4]/2.e-6
    df=J@d[access.ii,access.jj]
    rel=np.linalg.norm(df-dx)/np.linalg.norm(dx)
    assert rel<1e-8
    for r in read('new_audit.csv'):
        assert int(r['noise_violations'])==0 and int(r['excluded_wrong'])==0 and float(r['true_passive_max'])<=1
    print(json.dumps(dict(records=counts,checks=len(results),max_abs_table_diff=max(results),J_rel=rel)))
if __name__=='__main__':audit()
