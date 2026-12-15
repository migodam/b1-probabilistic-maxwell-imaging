"""Offline field audits and separate constrained bare / matched-environment solves."""
from common_em import *
from yee import Yee,rss_mib
from contacts import controls,terms,I
from acquire_em import field_path,layout
from time import perf_counter,process_time
from scipy.constants import mu_0
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from numpy.linalg import norm,solve,inv
import argparse
CHECK=RUN/'auxiliary'


def yf(S):return solve(I+S,I-S)


def rel(x,y):return 100*norm(x-y)/max(1.e-30,norm(y))


def voltage_truth(mesh,f):
    """Unmatched bare device. Magnetic/electric field and port currents solved together."""
    begin=perf_counter();cpu=process_time()
    P=mesh.pads['q'];B=mesh.pads['t'];G=controls(f)[-1]
    v=sp.csr_matrix(B)
    a=mesh.A+v@sp.csr_matrix(G)@v.T
    Q=sp.csr_matrix(P)
    K=sp.bmat([[a,-Q],[-Q.T,None]],format='csc')
    rhs=np.zeros((mesh.n+2,2),complex);rhs[-2:]=-I
    fac=splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=.01)
    z=fac.solve(rhs)
    res=norm(K@z-rhs)/norm(rhs)
    Y=z[-2:]*ZREF;E=z[:-2]
    info=dict(voltage_residual=res,unknowns=K.shape[0],nnz_lu=fac.nnz,elapsed_s=perf_counter()-begin,
          cpu_s=process_time()-cpu,rss_mib=rss_mib())
    return Y,E,info


def auxiliary(g,f,repeat=False):
    """The raw states used here never enter estimate_em.py."""
    CHECK.mkdir(parents=True,exist_ok=True)
    logs=[]
    for name in ('bare','wall','slot'):
        path=CHECK/(case(g,f,name)+'.npz')
        m=Yee(g,name);m.base(f)
        if name=='bare':
            Y,X,info=voltage_truth(m,f)
            S=solve(I+Y,I-Y)
            with np.load(field_path(g,f,'bare','bare')) as z:
                direct=yf(z['S']);info.update(voltage_y_pct=rel(Y,direct))
            assert info['voltage_y_pct']<1.e-7
        else:
            P=m.pads
            T=[(P['a'],I/ZREF),(P['p'],I/ZREF),(P['t'],controls(f)[-1])]
            X,S,info=m.solve('q',T);Y=yf(S)
            with np.load(field_path(g,f,name,'isolation')) as packet:
                forward=P['q'].T@packet['E']/np.sqrt(ZREF)
            reverse=P['a'].T@X/np.sqrt(ZREF)
            info.update(reverse_defect=norm(reverse.T-forward),leak_max=float(abs(forward).max()))
            assert info['reverse_defect']<1.e-8
        if repeat and path.exists():
            with np.load(path) as z:
                assert rel(z['E'],X)<1.e-6 and rel(z['Y'],Y)<1.e-6
        else:save(path,E=X,Y=Y,S=S)
        logs.append(dict(grid=g,frequency_ghz=f,layout=name,file='auxiliary/'+path.name,**info))
    return logs


def rectangular(arr,index):
    shape=(*index.shape,2)
    field=np.zeros(shape,complex)
    field[index>=0]=arr[index[index>=0]]
    return field


def poynting(m,E):
    # Edge voltage and physical face fields at the two sides of the central section.
    mid=int(round(12./m.h[0]))
    B=m.C@E;H=[];i=0
    h=m.h*.001
    for axis in range(3):
        shape=m.dims.copy();shape[axis]+=1
        n=int(np.prod(shape))
        H.append(-B[i:i+n].reshape((*shape,2))*h[axis]/(1j*m.omega*mu_0*np.prod(h)))
        i+=n
    ey=rectangular(E,m.edges[1][mid])/h[1]
    ez=rectangular(E,m.edges[2][mid])/h[2]
    hy=.5*(H[1][mid-1]+H[1][mid])
    hz=.5*(H[2][mid-1]+H[2][mid])
    flux=np.real(np.sum(ey*hz.conj(),axis=(0,1))-np.sum(ez*hy.conj(),axis=(0,1)))*h[1]*h[2]
    return flux


def audit_state(m,f,board,state,Ybare,Yenv):
    with np.load(field_path(m.grid,f,board,state)) as a:
        X=a['E'];S=a['S']
    src,devices=terms(m,f,board,state);P=m.pads
    B=P[src]
    rhs=(2./np.sqrt(ZREF))*B
    r=(m.C.T@(m.nu[:,None]*(m.C@X)))/(1j*m.omega)+1j*m.omega*m.eps[:,None]*X-rhs
    r+=B@(B.T@X)/ZREF
    dissipate=-m.omega*m.eps.imag
    energy=X.conj().T@(dissipate[:,None]*X)
    for basis,load in devices:
        U=basis.T@X
        r+=basis@(load@U)
        energy+=U.conj().T@((load+load.conj().T)/2)@U
    power=norm(I-S.conj().T@S-energy)
    axes=[0,*np.cumsum([len(q) for q in m.coords])]
    efrac=np.array([norm(X[axes[j]:axes[j+1]]*np.sqrt(m.eps.real[axes[j]:axes[j+1],None]))**2
                    for j in range(3)])
    efrac/=efrac.sum()
    record=dict(grid=m.grid,frequency_ghz=f,layout=board,state=state,
                maxwell=norm(r)/norm(rhs),power_matrix=power,
                port_readout=norm(B.T@X/np.sqrt(ZREF)-I-S),
                Ex_fraction=efrac[0],Ey_fraction=efrac[1],Ez_fraction=efrac[2])
    assert max(record['maxwell'],record['power_matrix'],record['port_readout'])<1e-8
    if board not in CONFIG:return record,None
    flux=poynting(m,X)
    tables,za,zb,extp,extq,dut=controls(f)
    x=np.concatenate(m.coords,axis=0)[:,0]
    right=((x>12.+1e-8)*1.+(abs(x-12.)<=1e-8)*.5)
    loss=np.sum((right*dissipate)[:,None]*abs(X)**2,axis=0)
    v=lambda key:P[key].T@X
    delivered=(v('p')-v('q'))/(zb if state=='series' else za)
    if state=='hold_q':delivered-=extq@v('q')
    if state=='isolation':delivered=-v('q')/ZREF
    load_loss=np.real(np.sum(v('t').conj()*(dut@v('t')),axis=0))
    connector_power=np.real(np.sum(v('q').conj()*delivered,axis=0))
    closure=loss+load_loss-connector_power-flux
    record.update(flux_a1=flux[0],flux_a2=flux[1],connector_a1=connector_power[0],
                  connector_a2=connector_power[1],flux_closure=max(abs(closure)))
    # For each incident column compare connector current with terminal voltage.
    if state=='isolation':return record,None
    U=ZREF*delivered@inv(v('q'))
    record.update(q_voltage_cond=np.linalg.cond(v('q')),isolated_relation_pct=rel(U,Ybare),
                  env_relation_pct=rel(U,Yenv),env_bare_pct=rel(Yenv,Ybare))
    return record,U


def audit_block(g,f):
    data=[]
    yb=load(CHECK/(case(g,f,'bare')+'.npz'))['Y']
    geometry=''
    for board in ('bare','feed','wall','shift','spread','slot'):
        if layout(board)!=geometry:
            geometry=layout(board);m=Yee(g,geometry);m.base(f)
        states=[board] if board in ('bare','feed') else [*CAL,*EXT]+(['isolation'] if board in ('wall','slot') else [])
        ye=load(CHECK/(case(g,f,geometry)+'.npz'))['Y'] if board in CONFIG else yb
        ref=None
        for state in states:
            row,u=audit_state(m,f,board,state,yb,ye)
            if u is not None:
                if ref is None:ref=u
                row['relation_change_from_off_pct']=rel(u,ref)
            data.append(row)
    return data


def audit_auxiliary(g,f,name):
    """Check constrained / reverse-transfer packets directly from their stored fields."""
    result=load(CHECK/(case(g,f,name)+'.npz'))
    X=result['E'];Y=result['Y'];S=result['S']
    m=Yee(g,name);m.base(f);P=m.pads
    q=P['q'];vq=q.T@X
    rhs=q@(Y/ZREF) if name=='bare' else 2.*q/np.sqrt(ZREF)
    r=m.C.T@(m.nu[:,None]*(m.C@X))/(1j*m.omega)+1j*m.omega*m.eps[:,None]*X-rhs
    devices=[(P['t'],controls(f)[-1])]
    power=X.conj().T@((-m.omega*m.eps.imag)[:,None]*X)
    if name=='bare':
        expected=(Y+Y.conj().T)/(2*ZREF)
        port=norm(vq-I)
        with np.load(field_path(g,f,name,name)) as old:
            reverse=norm(Y-yf(old['S']))
    else:
        expected=I-S.conj().T@S
        devices.extend([(P['a'],I/ZREF),(P['p'],I/ZREF)])
        port=norm(vq/np.sqrt(ZREF)-I-S)
        r+=q@(vq/ZREF)
        with np.load(field_path(g,f,name,'isolation')) as old:
            reverse=norm((P['a'].T@X).T-q.T@old['E'])/np.sqrt(ZREF)
    for basis,load_matrix in devices:
        voltage=basis.T@X
        r+=basis@(load_matrix@voltage)
        power+=voltage.conj().T@((load_matrix+load_matrix.conj().T)/2)@voltage
    metrics=dict(residual=norm(r)/norm(rhs),power_relative=norm(power-expected)/norm(expected),
                 voltage_or_wave=port,reverse_or_bare_Y=reverse,y_s=norm(yf(S)-Y))
    assert max(metrics.values())<1.e-8
    return dict(grid=g,frequency_ghz=f,layout=name,**metrics)


def run(grids,frequencies,repeat=False,checkonly=False):
    CHECK.mkdir(exist_ok=True,parents=True)
    all_checks=[];all_aux=[];aux_audit=[]
    for g in grids:
        for f in frequencies:
            t=perf_counter()
            log=CHECK/(case(g,f,'checks')+'.csv')
            if not checkonly:
                aux=auxiliary(g,f,repeat)
                if not repeat:save_csv(log,aux)
            else:aux=read_csv(log)
            aux_audit.extend(audit_auxiliary(g,f,name) for name in ('bare','wall','slot'))
            checks=audit_block(g,f)
            err=max(float(r.get('flux_closure',0)) for r in checks)
            all_checks.extend(checks);all_aux.extend(aux)
            print(g,f,'max flux mismatch',err,'elapsed',round(perf_counter()-t,2),'s',flush=True)
            assert err<1.e-8
    if tuple(grids)==tuple(PRIMARY) and tuple(frequencies)==tuple(FREQ):
        save_csv(TABLES/'field_audit.csv',all_checks)
        save_csv(TABLES/'auxiliary.csv',all_aux)
        save_csv(TABLES/'auxiliary_audit.csv',aux_audit)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--grid',nargs='+',choices=tuple(GRIDS),default=PRIMARY)
    p.add_argument('--frequency',nargs='+',type=float,default=FREQ)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--repeat',action='store_true')
    args=p.parse_args();run(args.grid,args.frequency,args.repeat,args.check_only)
