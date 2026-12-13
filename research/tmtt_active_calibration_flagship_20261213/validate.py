"""Offline reconstruction using the archived complex arrays and coefficients."""
from common import *
from sources import *
from score import direct
from chord import resonator
from scattering import readout,upper
from scipy.interpolate import interp1d
def transfer():
    rows=[]
    for name in [*MEASURED,'EM-line','EM-bent']:
        z=dict(np.load(O/'external'/(name+'.npz')))
        f=z['f']/1e9;ids=z['ids'];test=np.ones(len(f),bool);test[ids]=False
        ref=z['reciprocal'];grid=z['dense_f']
        assert len(grid)==14001
        for k in ['physical','mapped']:
            model={i.split('__')[1]:v for i,v in z.items() if i.startswith(k+'__')}
            def val(x):
                w=weights(model)
                return sum(t*direct(model['c'+str(i)],model['p'+str(i)],2,x if k=='physical' else bw(x,f))
                               for i,t in enumerate(w) if t>0)
            np.testing.assert_allclose(val(grid),z[k+'_dense'],atol=2e-7,rtol=1.e-8)
            np.testing.assert_allclose(val(f),z[k],atol=2e-7,rtol=1.e-8)
        with np.load(O/'chord'/(name+'.npz')) as c:
            methods={k:interp1d(f[ids],c[k],axis=0)(f) for k in ['both','project']}
            if name=='NPL':
                p=np.zeros_like(ref);p[:,0,0]=resonator(f,c['resonator']);methods['resonator']=p
        methods.update({k:cy(z[k]) for k in ['local','band','physical','mapped','physical_pre','mapped_pre']})
        v=dict(np.load(O/'scattering'/(name+'.npz')))
        np.testing.assert_allclose(readout(v,f),v['pred'],atol=1.e-7)
        assert upper(v['poles'],v['c'])[0]*v['g']<1
        methods['S_bank']=v['pred']
        for m,s in methods.items():
            rows.append(dict(key=name,method=m,n_train=len(ids),n_hold=int(test.sum()),sample_max=norm(s-ref)[ids].max(),
                        hold_max=norm(s-ref)[test].max(),hold_raw=norm(s-z['raw'])[test].max(),
                        hold_Y=100*rel(cy(s),cy(ref))[test].max()))
    wcsv('transfer_replay.csv',rows)
def large():
    rows=[]
    for n in (16,64):
        d=O/'large';a=dict(np.load(d/f'fit{n}.npz'));w=dict(np.load(d/f'wave{n}.npz'))
        y=np.load(d/f'truth{n}.npz')['truth'];basis=w['basis']
        out=np.zeros((len(y),n),complex);mass=np.zeros(n)
        for k in a:
            if k.startswith('mode'):
                j,r,_=a[k];v=k[4:];mass[int(j)]+=r
                out[:,int(j)]+=r*direct(a['coef'+v],a['pole'+v],1,w['f'])[:,0,0]
        np.testing.assert_allclose(mass,1)
        v=np.einsum('fj,kj,ij->fki',out,basis,basis)
        np.testing.assert_allclose(a['vf'],v,atol=1e-9)
        rows.append(dict(n=n,local=max(100*rel(a['local'],y)),fit=max(100*rel(v,y)),delta=abs(v-a['vf']).max()))
    wcsv('modal_replay.csv',rows)
def badcov():
    rows=[];recovery=[]
    for k in ['parallel-5','parallel+5']:
        raw=np.load(O/'mems/legal'/('T07_'+k+'.npz'))['wave']
        fixture0=characterize(fixture(F,4,False))
        known,ideal,board=fixture0
        a,d=calibrate(wave=raw,fixture=fixture0,controls=False)
        recovery.append(dict(case=k,status=a['status'],issue=a['issue'],drop=sum(a.get('drop',[])),
                         repaired=sum(len(z.get('symmetrized',[])) for z in d.get('anchors',[])),
                         cpu=a['time'][1] if 'time' in a else ''))

        for j in range(len(known)):
            chart,_,_=small_chart(known[j],raw[:5,j],ideal[j])
            loc=Local(chart,board[j],np.stack([raw[6,j],np.zeros((4,4),complex)]))
            _,_,roots=loc.roots(mixed=True);anc=anchor_covariance(chart,known[j],SIGMA)
            for h,r in enumerate(roots):
                _,J=loc.rj(r.u);T=np.hstack([-J[20:]@np.linalg.pinv(J[:20],rcond=1e-11),np.eye(20)])
                C=loc.raw_covariance(r.u,known[j],SIGMA,chart_cov=anc);cov=T@C@T.T
                try:np.linalg.cholesky(cov)
                except np.linalg.LinAlgError:
                    e=np.linalg.eigvalsh((cov+cov.T)/2)
                    rows.append(dict(case=k,GHz=F_GHZ[j],root=h,largest=e[-1],smallest=e[0],
                                     asym=np.linalg.norm(cov-cov.T)/np.linalg.norm(cov),condition=np.linalg.cond(cov)))
    wcsv('recovered.csv',recovery)
    if rows:wcsv('badcov.csv',rows)
    print('Failed conditional covariance factors',len(rows))
def add_check():
    rows=[]
    for file in sorted((O/'additive').glob('*.npz')):
        name,front,sigma,m=file.stem.split('_')
        z=np.load(O/'external'/(name+'.npz'));s=z['reciprocal'][z['ids']]
        a=np.load(file);u=np.stack([calibrate('additive',waves=w,g=.58)['y'] for w in a['wave'].transpose(1,0,2,3)])
        np.testing.assert_allclose(u,a['y'],rtol=1e-6,atol=1e-7)
        mask=np.linalg.svd(s,compute_uv=False)[:,0]<1
        e=100*rel(u,cy(s))
        rows.append(dict(key=name,front=front,sigma=sigma,states=m,n=len(s),strict=int(mask.sum()),peak=max(e),
                         peak_strict=max(e[mask]),median=np.median(e)))
    assert len(rows)==60
    wcsv('additive_replay.csv',rows)
if __name__=='__main__':
    add_check()
    transfer();large();badcov()
