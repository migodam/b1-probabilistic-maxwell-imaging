"""Raw tangent, principal-angle and independently stamped two-DUT checks."""
import json
import numpy as np
from tail_run import F, HERE, iq_input, boards, feed, wave, resistor_fixture, external_loads, STATES, HOLD
from circuit_twin import make_board, CORNERS
from touchstone_io import Z0, blocks, y_to_s


def run(n, board, upstream, bank, i):
    u=resistor_fixture(F,n,i,True)
    e=np.eye(n)
    t=iq_input(n,1)
    a,b=np.triu_indices(n)
    base=np.zeros((len(a),n,n))
    base[np.arange(len(a)),a,b]=base[np.arange(len(a)),b,a]=1
    rows=[];common=[];triggered=[];fd=[];equal=[]
    wave_norm=0.
    for name in (*STATES,'series','series_witness',*bank):
        state=HOLD.get(name,name)
        mat=u+bank.get(name,0)
        pp,pq,qp,qq=blocks(board[state])
        transfer=np.linalg.solve(qq+mat,qp).swapaxes(-1,-2)
        y=pp-transfer@qp
        g=np.linalg.inv(e+y)
        sr=y_to_s(y)
        _,fb,fc,ff=blocks(upstream)
        left=fb@np.linalg.inv(e-sr@ff)@g@transfer
        right=transfer.swapaxes(-1,-2)@g@np.linalg.solve(e-ff@sr,fc)
        j=(-2*left[:,None]@base@right[:,None])[:,:,a,b].swapaxes(1,2)
        v=(-2*left@t@right)[:,a,b]
        numeric=((wave(upstream,board[state],mat+.1*t)-wave(upstream,board[state],mat-.1*t))/.2)[:,a,b]
        rows.append(j);common.append(v);fd.append(numeric)
        triggered.append(v if state=='series_witness' else np.zeros_like(v))
        wave_norm=max(wave_norm,np.max(abs(wave(upstream,board[state],mat))))
    rows=np.concatenate(rows,axis=1)
    v=np.concatenate(common,axis=1);a0=np.concatenate(triggered,axis=1)
    # Complex unrestricted reciprocal per-bin material. Realification gives identical projection.
    std=np.tile(np.where(a==b,1.,1/np.sqrt(2)),len(common))
    rows=rows/std[None,:,None]
    v=v/std;a0=a0/std
    results={}
    for key,signal in [('same_plane',v),('third_arm_only',a0)]:
        residual=[]
        for jac,tail in zip(rows,signal):
            coef=np.linalg.lstsq(jac,tail,rcond=1e-12)[0]
            residual.append(tail-jac@coef)
        sine=np.linalg.norm(residual,axis=1)/np.linalg.norm(signal,axis=1)
        band=np.linalg.norm(residual)/np.linalg.norm(signal)
        results[key]=dict(band_sine=float(band),band_angle_deg=float(np.rad2deg(np.arcsin(band))),
                          sine_min=float(min(sine)),sine_max=float(max(sine)))
    results['raw_tangent_fd_relative']=float(np.linalg.norm((np.concatenate(fd,axis=1)/std)-v)/np.linalg.norm(v))
    results['baseline_min_eig_Siemens']=float(np.linalg.eigvalsh((u+u.swapaxes(-1,-2).conj())/(2*Z0)).min())
    uc=u+100*t
    results['alternative_min_eig_Siemens']=float(np.linalg.eigvalsh((uc+uc.swapaxes(-1,-2).conj())/(2*Z0)).min())
    results['rms_raw_derivative_per_fF']=float(np.sqrt(np.mean(np.abs(np.concatenate(common,axis=1))**2)))
    return results


def main():
    out={}
    for n in (2,4):
        online=boards(F,n,'nominal',0,jump='cap',witness=True)
        cable=feed(F,n,2)
        bank=external_loads(F,n)
        for case in range(3):
            out[f'n{n}_dut{case+1}']=run(n,online,cable,bank,case)
        stamped=make_board(F,n,'series_witness',CORNERS['nominal'],jump='cap',tail_ff=100.,witness=True)
        expected=online['series_witness'].copy()
        expected[:,n:,n:]+=iq_input(n,100.)
        out[f'n{n}_independent_nodal_stamp_max_abs']=float(abs(expected-stamped).max())
    evidence=HERE/'evidence'
    evidence.mkdir(exist_ok=True)
    (evidence/'tail_tangent.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
