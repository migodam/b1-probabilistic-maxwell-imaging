"""Development after C3: distinguish origin error from inconsistent coordinates."""
from access import *
from concurrent.futures import ProcessPoolExecutor
def pooled(data,tau,cal):
    m=chart(standards(4),cal[:,:5])
    anchor=decode(m,cal[:,0]);Y0=recover(sym(anchor-decode(m,cal[:,5])),.65)
    B=decode(m[None,:],data[:,None])-anchor[None,:]
    V=np.vander(np.linspace(-1,1,NH),3)
    wt=np.vander(2*tau-1,3)@np.linalg.pinv(V)
    return sym(cy(Y0.mean(axis=0)+np.einsum('ij,ijab->iab',wt,B)))
def run(idx):
    out=[]
    for mode in COND:
        ident=f'c3_d{idx:02d}_{mode}'
        z=unpack(D/'legal'/(ident+'.npz'));saveit={}
        arms=[('monitor16',16,0),('once',10,1),('active5',10,5),('pooled',10,5)]
        if mode=='ideal':arms+=[('direct',0,0)]
        for key,r,s in arms:
            start=tick()
            if key=='pooled':
                Ys=pooled(z['data'],z['tau'],z['cal'])
                w=weights(z['mon'][:,:10])
            elif key=='direct':Ys,w=z['data'],np.ones(10)
            else:Ys,w=pre(z['data'],z['tau'],z['mon'][:,:r],z['cal'][:s] if s else None)
            S,j,logs=estimate(z['L'],Ys,w,project=True)
            held=model(S,z['check'],False)
            elapsed=tick()-start
            out.append(dict(id=ident,method=key,condition=mode,dut=idx,estimate=int(j),validation=logs[j,-1],
                       reads=NFIT+r*NH+s*6,wall=elapsed[0],cpu=elapsed[1]))
            saveit.update({key:S,key+'_wave':held,key+'_validation':logs,key+'_weights':w,key+'_corrected':Ys})
        save(D/'pred'/('project_'+ident+'.npz'),**saveit)
        print(ident,flush=True)
    (D/f'project_locked_{idx}.json').write_text(json.dumps(out))
def evaluate(prefix='project',file='projected.csv'):
    rows=[]
    for idx in range(15):
        for a in json.loads((D/f'{prefix}_locked_{idx}.json').read_text()):
            name=a['id']+'.npz';t0=unpack(D/'truth'/name);z=unpack(D/'legal'/name);pred=unpack(D/'pred'/(prefix+'_'+name))
            key=a['method'];S=t0['S'];A=pred[key]
            Y=pred[key+'_wave'];ref=t0['hold']
            orig=model(S,z['L']);d=pred[key+'_corrected']-orig
            a.update(S_pct=err(A,S),hidden_pct=err(A[4:,4:],S[4:,4:]),accessible_pct=err(A[:4,:4],S[:4,:4]),
                     wave_pct=100*np.linalg.norm(Y-ref)/np.linalg.norm(ref),wave_max=err(Y,ref).max(),
                     sigma1=norm2(A),mean_offset=norm(d.mean(0)),err_variation=np.sqrt(np.mean(norm(d-d.mean(0))**2)))
            rows.append(a)
    write(file,rows)
if __name__=='__main__':
    import sys
    if 'predict' in sys.argv:
        with ProcessPoolExecutor(max_workers=int(os.environ.get('PAPERC_JOBS','3'))) as pool:list(pool.map(run,range(15)))
    if 'score' in sys.argv:evaluate()
