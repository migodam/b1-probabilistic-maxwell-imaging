"""Archive-only verification with an independent passive-current Schur complement."""
from common import *
from constrained import calibration
import csv
def read(name):
    with (OUT/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def schur(z,fr,codes,r,name):
    # Eliminate passive currents first. The actuator and parasitic order differ by route.
    active=hw.ROUTES[np.broadcast_to(r,len(codes))]
    passive=hw.OTHERS[np.broadcast_to(r,len(codes))]
    s=hw.components(fr)[codes]
    aa=z[active[:,:,None],active[:,None,:]]+np.eye(4)*(50+hw.tune(fr))
    ab=z[active[:,:,None],passive[:,None,:]]
    bb=z[passive[:,:,None],passive[:,None,:]]+np.eye(8)*s[:,:,None]
    r=-np.linalg.solve(bb,ab.transpose(0,2,1))
    T=2*np.sqrt(50)*np.linalg.inv(aa+ab@r)
    gain=hw.gain(name)
    i=np.empty((len(codes),12,4),complex)
    i[np.arange(len(i))[:,None],active]=T
    i[np.arange(len(i))[:,None],passive]=r@T
    return gain**2*pack(np.eye(4)-np.sqrt(50)*T),gain*i
def verify_binary(rec):
    ref=np.load(OUT/'increment.npz')
    z=ref['z'];zz=ref['zz'];k=ref['Dz']
    S=[]
    for pair in ['01','02','12']:
        v=ref[pair+'_V']
        assert la.norm(v.T@v-np.eye(16))<1e-10
        dz=k@v
        D=np.empty((16,12,12),complex)
        D[:,e,f]=dz.T;D[:,f,e]=dz.T
        maxdist=[]
        for codes in np.array_split(ALL,48):
            w,i=schur(z,3.,codes,0,'S1')
            x=pack(.5*i[:,None].transpose(0,1,3,2)@(D[None]@i[:,None]))
            x=np.concatenate((x.real,x.imag),axis=-1)
            maxdist.extend(peak(x)*(.1*np.sqrt(P*K)/SIG))
        S.append(d.rel(np.array(maxdist),ref[pair+'_peak']))
    rec['binary_all_code_increment']=max(S)
    assert max(S)<1e-6
    c=binary([0,2])
    delta=schur(zz,3.,c,0,'S1')[0]-schur(z,3.,c,0,'S1')[0]
    rec['binary256_norm']=la.norm(delta)
    assert la.norm(delta)<1e-11
def verify_old(rec):
    obj=[]
    for name in ['S1','S2','S3']:
        info=np.zeros(6);U=np.zeros(6)
        src='S1' if name=='S1' else 'S2'
        rows=json.loads((OUT/f'old_{name}_matched.json').read_text())
        for row in rows:
            fr=row['fr']
            z=np.load(OUT/f'old_{src}_{round(fr*1000)}.npz')
            P0,ix,w=calibration(name,fr)
            ir=np.arange(len(P0))//N
            for j,(v,dv,cert) in enumerate(zip(z['z'],z['dz'],row['solutions'])):
                values=[]
                for r in range(len(P0)//N):
                    _,i=schur(v,fr,ALL,r,name)
                    jac=.5*pack(i.transpose(0,2,1)@(dv@i))
                    values.append(np.sum(abs(jac)**2,axis=1)/SIG**2)
                b=np.concatenate(values)
                dual=np.array(cert['dual'])
                slack=(dual[0]+P0@dual[1:])-b
                wi=np.array(cert['weights'])
                rows0=cert['indices']
                lo=wi@b[rows0]
                scale=max(dual[0],1e-28)
                obj.append([max(0,-min(slack))/scale,max(abs(wi@P0[rows0])),abs(dual[0]-lo)/scale])
                U[j]+=K*dual[0]
                info[j]+=b[ix]@w
                np.testing.assert_allclose(b[ix]@w,row['plan'][j],rtol=1e-10)
        if name=='S1':base=U.copy()
        else:
            col=name+'_over_S1max'
            ref=np.array([float(r[col]) for r in read('old_ratios')])
            np.testing.assert_allclose(np.sqrt(info/base),ref,rtol=1e-10)
    r=np.max(obj,axis=0)
    assert r.max()<1e-8
    rec.update(old_LPs=len(obj),old_max_dual_violation=r[0],old_moment=r[1],old_gap=r[2])
def verify_pairwise(rec):
    # Re-evaluate every S3 signed pair with the frozen 20-slot schedule, then recompute bounds.
    errs=[];mismatches=[];eps=[]
    cal=calibration('S3',3.15)[0]
    for stat in read('finite'):
        if stat['arm']!='S3':continue
        tag=stat['weights']
        f=np.load(OUT/f"finite_S3_{tag}_{float(stat['amp']):g}.npz")
        for j,(idx,w) in enumerate(zip(f['rows'],f['dwells'])):
            c,r=ALL[idx%N],idx//N
            x=schur(f['Z'][0,j],3.15,c,r,'S3')[0]
            y=schur(f['Z'][1,j],3.15,c,r,'S3')[0]
            power=np.sum(abs(x-y)**2,axis=1)/SIG**2
            ref=f['tail'][j,j]+f['pilot'][j]
            mismatches.append(max(abs(w@cal[idx]))/K)
            errs.append(abs((power@w)/ref-1))
            assert abs(w.sum()-K)<1e-8 and w.min()>.01 and w.max()<10
        static_lb=ndtr(-.5*np.sqrt(K*f['dual'][0]))
        miss=np.minimum(1,np.sum(ndtr(-f['margin']),axis=2))
        risk_ub=(miss+(1-miss)*ndtr(-.5*np.sqrt(f['tail'].diagonal()))).mean()
        kl_lo=(f['pilot']+(1-miss)*f['tail'].diagonal()).mean(axis=1).min()/(K*f['dual'][0])
        eps.extend([abs(static_lb-float(stat['static_error_lb'])),abs(risk_ub-float(stat['adaptive_error_ub'])),
                     abs(kl_lo-float(stat['KLratio_lower']))])
        assert (f['decision']!=np.arange(2)[:,None,None]).sum()==int(stat['error_n'])
        assert (f['guess']!=np.arange(16)[None,:,None]).sum()==int(stat['miss'])
    assert len(errs)==96 and max(errs)<1e-7 and max(mismatches)<1e-9 and max(eps)<1e-8
    rec.update(S3_paths_checked=len(errs),S3_secant_relerr=max(errs),S3_power_mismatch=max(mismatches),
               S3_risk_replay=max(eps))
def all_secants():
    start=d.clock()
    checks=[]
    for name in ['S1','S2','S3']:
        P0=calibration(name,3.15)[0]
        for stat in read('finite'):
            if stat['arm']!=name:continue
            tag=stat['weights']
            f=np.load(OUT/f"finite_{name}_{tag}_{float(stat['amp']):g}.npz")
            total=[]
            for route in range(len(P0)//N):
                agg=np.zeros(N)
                for j in range(f['Z'].shape[1]):
                    a0=schur(f['Z'][0,j],3.15,ALL,route,name)[0]
                    a1=schur(f['Z'][1,j],3.15,ALL,route,name)[0]
                    agg+=np.sum(abs((a0-a1)/SIG)**2,axis=1)
                total.append(agg/f['Z'].shape[1])
            b=np.concatenate(total)
            dual=f['dual']
            lo=f['wt']@b[f['idx']]
            vio=max(0.,float((b-dual[0]-P0@dual[1:]).max()))
            gap=abs(dual[0]+vio-lo)/lo
            matched=max(abs(f['wt']@P0[f['idx']]))
            assert gap<1e-7 and matched<1e-8
            rec=dict(name=name,weights=tag,amp=stat['amp'],states=len(P0),dual_violation=vio/lo,
                gap=gap,power_mismatch=matched,safe_error_lb=ndtr(-.5*np.sqrt(K*(dual[0]+vio))))
            print(rec,flush=True)
            checks.append(rec)
    if '--record' in sys.argv:
        outcsv('secants_check',checks)
        write_cost(start,'secants_check')
if __name__=='__main__':
    if '--secants' in sys.argv:
        all_secants()
        raise SystemExit(0)
    start=d.clock();rec={}
    verify_binary(rec)
    verify_old(rec)
    if 'partial' not in sys.argv:verify_pairwise(rec)
    rec.update(d.runtime(start))
    print(json.dumps(rec,indent=2))
    if '--record' in sys.argv:d.dump(OUT/'verification.json',rec)
