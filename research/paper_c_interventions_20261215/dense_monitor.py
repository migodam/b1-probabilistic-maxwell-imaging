"""C3 diagnostic: replace diagonal time drift by full affine congruence on the same monitoring data."""
from access import *
from concurrent.futures import ProcessPoolExecutor
def dense(mon,data,tau):
    ref=mon[0];rc=ref-ref.mean(0);G=[np.eye(4,dtype=complex)];B=[0*G[0]]
    H=np.eye(16).reshape(16,1,4,4)
    for W in mon[1:]:
        A=G[-1]
        y=W-W.mean(0)
        for _ in range(6):
            J=H@rc@A.T;J=(J+t(J)).reshape(16,-1).T
            r=(y-A@rc@A.T).ravel()
            d=solve(J.conj().T@J+1.e-7*np.eye(16),J.conj().T@r+1.e-7*(np.eye(4)-A).ravel())
            A=A+d.reshape(4,4)
            if np.linalg.norm(d)<1e-8:break
        G.append(A);B.append(W.mean(0)-A@ref.mean(0)@A.T)
    M=inv(interp(np.array(G),tau))
    return M@(data-interp(np.array(B),tau))@t(M)
def run(idx):
    out=[]
    for mode in COND:
        ident=f'c3_d{idx:02d}_{mode}'
        z=unpack(D/'legal'/(ident+'.npz'));saveit={}
        for key,r,s in [('dense',16,0),('dense_once',10,1),('uncorrected',0,0)]:
            start=tick()
            if r:
                mon=z['mon'][:,:r];Ys=dense(mon,z['data'],z['tau']);w=weights(mon)
                if s:
                    cal=z['cal'][:1];M=chart(standards(4),cal[:,:5])[0];anchor=decode(M,cal[0,0])
                    Ys=sym(cy(recover(sym(anchor-decode(M,cal[0,5])),.65)+decode(M,Ys)-anchor))
            else:Ys,w=z['data'],np.ones(10)
            S,j,logs=estimate(z['L'],Ys,w,project=True)
            held=model(S,z['check'],False)
            elapsed=tick()-start
            out.append(dict(id=ident,method=key,condition=mode,dut=idx,estimate=int(j),validation=logs[j,-1],
                       reads=NFIT+r*NH+s*6,wall=elapsed[0],cpu=elapsed[1]))
            saveit.update({key:S,key+'_wave':held,key+'_validation':logs,key+'_weights':w,key+'_corrected':Ys})
        save(D/'pred'/('dense_'+ident+'.npz'),**saveit)
        print(ident,flush=True)
    (D/f'dense_locked_{idx}.json').write_text(json.dumps(out))
if __name__=='__main__':
    import sys
    from pooled import evaluate
    if 'predict' in sys.argv:
        with ProcessPoolExecutor(max_workers=int(os.environ.get('PAPERC_JOBS','3'))) as pool:list(pool.map(run,range(15)))
    if 'score' in sys.argv:evaluate('dense','dense_monitor.csv')
