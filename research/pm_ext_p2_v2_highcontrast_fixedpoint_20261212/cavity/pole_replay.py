"""Pure offline attribution. Existing 32^3 data and frozen estimates only."""
from replay import *
from large_fit import Assembly
from refine_score import project_to_fine
ROOT=BASE/'pole'
def details(k,lam,v):
    eye=np.eye(k);pp=np.eye(k,M)@np.eye(M,k)
    A,alpha=matrices(FREQ,lam,v,H0)
    F=solve(A,np.broadcast_to(np.eye(k,M),(len(FREQ),k,M)))
    # (f^2 C + .006i f V - Lambda)x = 0 after clearing the frequency denominators.
    C=(1+1j/Q)*eye+v+1j*H0*pp
    pencil=np.block([[np.zeros_like(v),eye],[solve(C,np.diag(lam)),solve(C,-.006j*v)]])
    z,U=np.linalg.eig(pencil)
    good=np.flatnonzero(z.real>.01)
    idx=good[abs(z[good]-FREQ[-1]).argmin()]
    pole=z[idx];x=U[:k,idx]
    err=norm((C*pole**2+.006j*pole*v-np.diag(lam))@x)/norm(x)
    assert err<1e-9 and pole.imag<0
    return dict(v=v,F=F,T=F[:,:M],smin=np.linalg.svd(A,compute_uv=False)[:,-1],
        pole=pole,err=err,participation=norm(x[:M])**2/norm(x)**2)
def main():
    summary=[];rows=[]
    for k in [70,114]:
        op=Assembly(k)
        phi,lam=basis(32,(k-26)//2);a=phi.reshape(-1,k)
        assert np.array_equal(lam,op.lam)
        blank=evaluate(FREQ,lam,np.zeros((k,k)))[0]
        for key in ('gap_e09','shell_e09','hollow_e09'):
            with np.load(BASE/'32/vault'/(key+'.npz')) as z:xs=z['xs']
            with np.load(BASE/'large/fits'/f'{key}_{k}_Port.npz') as z:est=z['x']
            true=a.T@(np.repeat(xs,3)[:,None]*a)
            vv=[true,op.mat(project_to_fine(xs,32)),op.mat(est)]
            ref,proj,pred=[details(k,lam,v) for v in vv]
            with np.load(BASE/'depth'/f'n32_k{k}'/'offline'/(key+'.npz')) as z:
                assert norm(S0*np.eye(M)+GAIN*ref['T']-z['S'])<1e-9
            for src,t in zip(['truth','projection','estimate'],[ref,proj,pred]):
                p=t['pole'];summary.append(dict(k=k,case=key,source=src,re=p.real,im=p.imag,
                    distance=abs(FREQ[-1]-p),halfwidth=-p.imag,detuning=(FREQ[-1]-p.real)/(-p.imag),
                    pole_residual=t['err'],coupling=t['participation'],mismatch=norm(t['v']-true)/norm(true)))
            for j,f in enumerate(FREQ):
                den=norm(ref['T'][j]-blank[j])
                dp=proj['T'][j]-ref['T'][j]
                de=pred['T'][j]-proj['T'][j]
                exact=pred['T'][j]-ref['T'][j]
                dV=pred['v']-true
                P=(1+.006j/f)*pred['F'][j].T@dV@ref['F'][j]
                err=norm(exact-P)/norm(exact)
                assert err<1e-8
                rows.append(dict(k=k,case=key,fGHz=f,true_min=ref['smin'][j],projection_min=proj['smin'][j],
                    estimate_min=pred['smin'][j],relative=norm(exact)/den,projection=norm(dp)/den,
                    estimate_vs_projection=norm(de)/den,cosine=np.vdot(dp,de).real/norm(dp)/norm(de),
                    port_factor=norm(exact)/norm(dV),identity=err,signal=abs(GAIN)*den))
    save_csv(ROOT/'poles.csv',summary);save_csv(ROOT/'response.csv',rows)
    with ZipFile(BASE.parent/'pec_pole.zip','w',ZIP_DEFLATED) as z:
        for p in sorted(ROOT.glob('*.csv')):z.write(p,p.name)
    print('complete',len(rows),flush=True)
if __name__=='__main__':main()
