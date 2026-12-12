"""Online stage. Only the in-memory legal waves, standards and external-load models enter fit()."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import csv
from pathlib import Path
from time import perf_counter, process_time
import sys
import numpy as np
from numpy.linalg import norm, inv, cond
from scipy.linalg import sqrtm
from geometry import J,lft,initialize,gn,matrix_chart,chart_matrix,Tangent,sym
import native_baseline as native
import native_array

HERE=Path(__file__).resolve().parent
STORE=Path(os.environ.get('P3_RF_STORE',HERE.parents[2]/'.artifacts'/HERE.parent.name/HERE.name))
PRED=STORE/'predictions'
INPUT=STORE/'inputs'


def write(rows,target):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with open(target,'w',newline='') as stream:
        f=csv.DictWriter(stream,fieldnames=cols,lineterminator='\n')
        f.writeheader();f.writerows(rows)


def conditions(path):
    obs=path.stem
    if obs.startswith('c2_'):
        family='C2'; f=float(obs.split('_f')[1].split('_')[0]); gpu='chord';dut=int(obs[6])
    elif obs.startswith('array_'):
        family='array64';f=float(obs.split('_f')[1].split('_')[0]);gpu='ring';dut=int(obs[-2:])
    elif obs.startswith('fault'):
        family='fault'+obs[5]; f=None; gpu=obs.split('__')[-1];dut=1
    else:
        family='board'+obs[8]+('_file' if 'touchstone' in obs else '')
        f=None;gpu='board';dut=int(obs.split('_dut')[1][0])
    with np.load(path,allow_pickle=False) as data:
        arr=dict(data)
    n=arr['y'].shape[-1]
    def get(k,i):
        return arr[k][i] if f is None else arr[k]
    for i in range(len(arr['freq']) if f is None else 1):
        freq=f if f is not None else arr['freq'][i]/1e9
        for graph in [gpu]+[k for k in ('chord_gap','ring','path','split') if k in arr]:
            y=get('y',i).copy(); raw=get('raw',i).copy()
            if graph!=gpu:
                y[-1],raw[-2]=arr[graph]
            info=dict(h=get('h',i))
            if family=='C2':
                info.update(series=arr['series'])
            elif f is None:
                info.update(bg=get('bg',i),board=get('board',i),hit=arr['hit'])
            for mult in ((1,20,100) if family=='C2' else (1,20)):
                waves=raw+(mult-1)*get('eps',i)
                ident=dict(observation_id=obs,family=family,dut=dut,n=n,frequency_ghz=freq,
                      bin=i,graph=graph,nominal=int(graph==gpu),noise_multiplier=mult)
                yield ident,y,waves,info


def predict(M,measured,loads,info):
    """Held wave contracts match the C2, array and RII parent scanners."""
    if isinstance(M,native.Chart):
        forward=M.apply
        backward=M.inverse
    else:
        T=inv(M)
        forward=lambda y: lft(M,y)
        backward=lambda w: lft(T,w)
    z=sym(backward(measured[-1]))
    h=info['h']
    if 'series' in info:
        a=-z; r=info['series'][0,0]
        u=sym((a+np.asarray(sqrtm(a@a+4*a/r),dtype=complex))/2)
        return u,forward(h)
    if 'board' in info:
        b=info['board'];bg=info['bg']
        ref=native.embedded(b,bg)
        u=native.unembed(b,ref+z)
        hp=native.embedded(b,u+h)+loads[info['hit']]-ref
        return u-bg,forward(hp)
    return z-sym(backward(measured[0])),forward(z+h)


def fit(method,y,w,info,direct=False):
    """Start/end costs exclude post-fit diagnostics and storage."""
    raw=w[:-1];n=len(y[0]);upper=np.triu_indices(n)
    results={}; arrays={}
    if method=='svd_gls':
        c0,diag=native._general_seed(y,raw)
        c,r=native._fit_reciprocal(y,raw,c0,np.asarray,upper)
        M=c if direct else chart_matrix(c)
        results.update(stop='native_'+str(r['optimizer_status']),attempts=r['function_evaluations'],
                     svd_residual_over_gap=diag['homogeneous_residual_over_gap'])
    elif method=='native_gls':
        ideal=y.copy()
        ring=np.eye(n)+np.roll(np.eye(n),1,axis=1)+np.roll(np.eye(n),-1,axis=1)
        ideal[-1]*=(ring>0)
        c,r=native.fit_chart(y,raw,ideal)
        M=c if direct else chart_matrix(c)
        results.update(stop='native_'+str(r['optimizer_status']),attempts=r['function_evaluations'],
                     fallback=int(r['fallback']))
    elif method=='native_ring':
        M,_=native_array.reciprocal_frame_multi_diag(y[:3],y[3:-1],y[-1],
                                                     raw[:3],raw[3:-1],raw[-1])
        results.update(stop='algebraic')
    else:
        seed,diag,(C,s,L)=initialize(y,raw,'spectral' if method=='sp_spec' else 'sdp')
        if method=='sp_sdp':
            arrays.update(C=C,s=s,L=L)
            results.update(diag)
        mode='eu' if method=='eu_sdp' else 'sp'
        M,diag,traj=gn(y,raw,seed,mode,point_out=direct)
        results.update(diag);arrays['trace']=traj
    u,h=predict(M,w,y,info)
    if direct:
        arrays.update(a=M.a,k=M.k,q=M.q)
        results.update(native_train_error=norm((M.apply(y)-raw)[:,*upper]))
        M=chart_matrix(M)
    assert all(np.isfinite(t).all() for t in (M,u,h))
    arrays.update(M=M,u=u,h=h)
    return arrays,results


def diagnostics(M,y,w):
    n=len(y[0]);j=J(n)
    row=dict(frame_cond=cond(M),constraint_defect=norm(M.T@j@M+2*j)/(2*norm(j)),
             train_error=norm((lft(M,y)-w[:-1])[:,*np.triu_indices(n)]))
    if n<64:
        row['cond_sp']=cond(Tangent(M,y,'sp').dense())
        row['cond_eu']=cond(Tangent(matrix_chart(M),y,'eu').dense())
    return row


def run(groups):
    PRED.mkdir(exist_ok=True,parents=True)
    for group in groups:
        rows=[]
        for path in sorted(INPUT.glob(group+'*.npz')):
            if path.stem.endswith('_truth'): continue
            output={}
            for idx,(ident,y,w,info) in enumerate(conditions(path)):
                if ident['n']==64:
                    methods=('native_ring','eu_sdp','sp_sdp')
                elif ident['family']=='C2':
                    methods=('svd_gls','eu_sdp','sp_sdp','sp_spec')
                else:
                    methods=('native_gls','svd_gls','eu_sdp','sp_sdp')
                # Deterministic rotation through the timer order.
                r=idx%len(methods)
                for method in methods[r:]+methods[:r]:
                    tag=f'{idx}_{method}_'
                    row=dict(**ident,idx=idx,method=method,status='ok')
                    t=perf_counter(); c=process_time()
                    try:
                        arrays,diag=fit(method,y,w,info)
                    except (FloatingPointError,ValueError,np.linalg.LinAlgError,ArithmeticError) as e:
                        row.update(status='failed',stop=str(e),seconds=perf_counter()-t,cpu_s=process_time()-c)
                    else:
                        row.update(seconds=perf_counter()-t,cpu_s=process_time()-c,**diag)
                        output.update({tag+k:v for k,v in arrays.items()})
                        tick=perf_counter()
                        row.update(diagnostics(arrays['M'],y,w))
                        row.update(diagnostic_s=perf_counter()-tick)
                    rows.append(row)
            np.savez_compressed(PRED/path.name,**output)
            print(group,path.stem,len(rows),'fits',sum(x['status']!='ok' for x in rows),'failed',flush=True)
        assert rows
        write(rows,PRED/(group+'_runs.csv'))


if __name__=='__main__':
    run(sys.argv[1:] or ['array','c2','pmhw09','fault'])
