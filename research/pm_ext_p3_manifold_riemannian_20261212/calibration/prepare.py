"""Offline only. Assemble public charts/targets and separate truth from frozen parent runs."""
from pathlib import Path
import sys, os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from numpy.linalg import inv, norm
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HW = ROOT/'research/port_maxwell_hardware_bench_20261209'
RAW = ROOT/'.artifacts/port_maxwell_full_audit_remediation_20261211/rf'
TWIN = ROOT/'.artifacts/port_maxwell_hardware_bench_20261209/touchstone'
STORE = ROOT/'.artifacts'/HERE.parent.name/HERE.name/'inputs'
STORE.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HW))
from simulate import (boards, feed, external_loads, resistor_fixture, wave, noise, loads_at,
                      HOLD, STATES, SIGMA)
from touchstone_io import s_to_y, read_s


def lft(M, y):
    n = len(M)//2
    return (M[:n,:n]@y + M[:n,n:])@inv(M[n:,:n]@y + M[n:,n:])


def save(id_, legal, truth):
    np.savez_compressed(STORE/(id_+'.npz'), **legal)
    np.savez_compressed(STORE/(id_+'_truth.npz'), **truth)


def c2():
    for d in range(1,4):
        for i in range(11):
            with np.load(RAW/'c2_phasor_captures'/f'd{d}_f{i:02d}_s0.npz') as z:
                obs=f'c2_dut{d}_f{1+i/2:g}_noise0_phasor_aligned'
                y=z['ideal_true_loads']
                u=inv(z['bare_z'][1])+z['ideal_common_off']
                M=z['front_matrix']@np.block([[np.zeros_like(u),np.eye(4)],[np.eye(4),u]])
                raw=z['ideal_raw'][1]
                eps=z['noise'][1]
                h=z['ideal_held_independent_load']
                assert norm(lft(M,y)+eps[:-1]-raw[:-1])<1e-10
                pre='ideal_iid_characterized_estimated_'
                S0=inv(z[pre+'z'][1])
                wp=lft(z[pre+'frame'][1],inv(S0+h))
                fault={}
                for name,edges in {'chord_gap':[(0,1)],'ring':[(0,2),(1,3)],
                    'path':[(0,2),(1,3),(0,1)],'split':[(0,2),(1,3),(0,1),(2,3)]}.items():
                    yt=y[-1].copy()
                    for a,b in edges:
                        yt[a,a]+=yt[a,b]; yt[b,b]+=yt[a,b]
                        yt[a,b]=yt[b,a]=0
                    fault[name]=np.stack([yt,lft(M,yt)+eps[-2]])
                save(obs,dict(y=y,raw=raw,eps=eps,h=h,series=z['ideal_true_series'],**fault),
                     dict(u=u,held=lft(M,h),frame=M,parentU=S0,parentW=wp))


def array():
    key='wide_2_finite_characterized_'
    for f in [.425,1,3,6]:
        for d in range(15):
            id_=f'array_n64_f{f:g}_dut{d:02d}'
            with np.load(RAW/'array_captures'/f'n64_g{f:g}_s{d:02d}.npz') as z:
                y=z[key+'declared']; M=z[key+'true_frame']; u=z[key+'true_delta']
                raw=np.concatenate((z[key+'raw'],z[key+'target_wave'][None]))
                eps=1e-4*np.sqrt(7/6)*np.stack([z['noise_'+k] for k in
                    ('off','g','2g','diag1','diag2','ring','target')])
                assert norm(lft(M,y)+eps[:-1]-raw[:-1])<1e-9
                assert norm(lft(M,u)+eps[-1]-raw[-1])<1e-9
                h=np.diag(np.geomspace(.34,1.48,64).astype(complex))
                c=.16-.04j
                h[0,0]+=c; h[-1,-1]+=c; h[0,-1]=h[-1,0]=-c
                P=z[key+'estimated_frame']; T=z[key+'estimated_target']
                fault={}
                if d==0 and f in (.425,6):
                    yt=y[-1].copy()
                    for name,i in [('path',0),('split',32)]:
                        yt[i,i+1]=yt[i+1,i]=0
                        fault[name]=np.stack([yt.copy(),lft(M,yt)+eps[-2]])
                save(id_,dict(y=y,raw=raw,eps=eps,h=h,**fault),dict(u=u,held=lft(M,u+h),frame=M,
                     parentU=T-lft(inv(P),raw[0]),parentW=lft(P,T+h)))


def pcb():
    for n in (2,4):
        saved=TWIN/f'n{n}'
        data=np.load(saved/'offline/board.npz')
        f=data['frequency_hz']; board=boards(f,n,'nominal',0)
        feeder=feed(f,n,1); bank=external_loads(f,n)
        y=loads_at(board,np.broadcast_to(np.eye(n),(len(f),n,n)))
        for i in range(4):
            d=min(i,2) if i!=3 else 0
            bg=resistor_fixture(f,n,d); u=resistor_fixture(f,n,d,True)
            rng=np.random.default_rng(7009+d if i!=3 else 27009+n)
            clean=np.stack([wave(feeder,board[state],bg) for state in STATES]+
                           [wave(feeder,board['off'],u)],axis=1)
            eps=np.stack([noise(np.zeros_like(bg),rng,SIGMA) for _ in range(6)],axis=1)
            raw=clean+eps
            h=np.stack(list(bank.values()),axis=1)
            hit=np.array([STATES.index(HOLD[k]) for k in bank])
            held=np.stack([wave(feeder,board[HOLD[k]],u+bank[k]) for k in bank],axis=1)
            online_board=board['off']
            reported_y=y
            if i==3:
                id_=f'pmhw09_n{n}_dut1__RII_touchstone'
                def read(part,k):
                    return read_s(saved/'regime_ii'/part/f'{k}.s{n}p',n,f)[1]
                a=np.stack([read('legal',s) for s in (*STATES,'target')],axis=1)
                assert norm(a-raw)<1e-8
                raw=a; held=np.stack([read('held',k) for k in bank],axis=1)
                h=np.stack([s_to_y(read('legal',k)) for k in bank],axis=1)
                bg=s_to_y(read('legal','blank_q'))
                reported_y=data['loads']; online_board=data['board0']
                with np.load(saved/'regime_ii/held/true_delta.npz') as gt:
                    u=gt['delta_q_y']+bg
            else:
                id_=f'pmhw09_n{n}_dut{i+1}__nominal_C0_D0'
            save(id_,dict(y=reported_y,raw=raw,eps=eps,h=h,freq=f,hit=hit,bg=bg,board=online_board),
                dict(u=u-bg,held=held))


if __name__=='__main__':
    for fun in (c2,array,pcb):
        fun(); print('prepared',fun.__name__,flush=True)
