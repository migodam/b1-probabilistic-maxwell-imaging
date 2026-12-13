"""Generate new observations. Original parent captures take priority when present."""
from array_paths import *
import parent_rf as R
from numpy.linalg import norm
from time import perf_counter
import itertools
SOURCE=ROOT/'.artifacts/port_maxwell_full_audit_remediation_20261211/rf/array_captures'
P3=ROOT/'research/pm_ext_p3_v2_siegel_symplectic_flagship_20261212/calibration'
PARENT=ROOT/'research/port_maxwell_full_audit_remediation_20261211/evidence'
NAMES=('off','g','2g','diag1','diag2','ring','target')
SWEEP=(.1,.3,1,3,10,30,100)
STRESS=range(0,15,3)


def history():
    if (P3/'curvature.csv').exists() and (P3/'results.csv').exists():
        stat={r['observation_id']:r['status'] for r in read(P3/'curvature.csv')}
        keys=('observation_id','dut','frequency_ghz','graph','mult','standard_snr_db','target_snr_db',
              'raw_u_pct','raw_held_pct','native_u_pct','native_held_pct','native_cross_pct','bm_u_pct',
              'bm_held_pct','bm_cross_pct','bm_total_s','bm_global','bm_strict','bm_opt','bm_component',
              'bm_frame_cond','bm_defect','label_agreement','old_opt')
        items=[dict(**{k:r[k] for k in keys},sdp=stat[r['observation_id']]) for r in read(P3/'results.csv')]
        assert len(items)==600
        write(HERE/'p3v2_600.csv',items)
    if (PARENT/'c_array_6ghz_diagnosis.csv').exists():
        a=[]
        for r in read(PARENT/'c_array_endpoints.csv'):
            if (r['n'] in ('16','64') and float(r['frequency_ghz'])==6 and r['model']=='finite_characterized'
                and r['range']=='wide'):
                a.append(dict(n=r['n'],dut=r['repeat'],k=r['diag_states'],length_mm=12,
                     raw_u_pct=r['diff_y_pct'],raw_held_pct=r['holdout_pct'],oracle_pct=r['known_frame_target_off_pct']))
        for r in read(PARENT/'c_array_6ghz_diagnosis.csv'):
            if r['trace_total_mm']=='4':
                a.append(dict(n=64,dut=r['repeat'],k=r['diagonal_states'],length_mm=4,
                     raw_u_pct=r['noisy_estimated_pct'],raw_held_pct='',oracle_pct=r['noisy_known_frame_pct']))
        assert len(a)==90
        write(HERE/'parent_90.csv',a)


def archived(n,dut):
    seed=71000+100*n+dut
    gen=np.random.default_rng(seed+920000)
    noises={key:R.sample_sym_noise(n,1.,gen) for key in NAMES}
    file=SOURCE/f'n{n}_g6_s{dut:02d}.npz'
    cases={}
    if file.exists():
        with np.load(file,allow_pickle=False) as z:
            for key in NAMES:
                assert norm(z['noise_'+key]-noises[key])<1e-11
                noises[key]=z['noise_'+key]
            for k in (1,2):
                stem=f'wide_{k}_finite_characterized_'
                cases[k]={q:z[stem+q] for q in ('declared','raw','target_wave','true_frame','true_delta')}
    return seed,noises,cases


def circuit(n,f,k,mm,seed):
    rng=np.random.default_rng(seed)
    base,dut=(R.make_dut(n,rng,offset=x) for x in (0.,.09))
    feed=R.background_matrix(f,n)
    fixed=R.fixed_off(f,n)
    u=R.action(feed,base)+fixed
    t=R.action(feed,dut)+fixed
    labels=R.diag_resistors(n,k,25.,350.)
    loads,off=R.physical_bank(f,n,labels,50.,'nominal',rng,half_trace=.0005*mm)
    zs=(R.RON+2j*np.pi*f*2*R.LEAD)/R.Z0
    frame=R.up_fixture(f,n)@R.series(zs*np.eye(n))@R.shift(u-fixed+off)
    return np.stack(loads),frame,t-u


def xtalk(M,ff,f):
    n=len(M)//2
    parasitic=np.zeros((n,n),complex)
    for i,j in R.ring_edges(n):
        R.edge(parasitic,i,j,2j*np.pi*f*50*ff*1e-15)
    C=R.w_to_y_matrix(n)
    return C@R.shift(parasitic)@(C*.5)@M


def fault_bridges(f,n,mm):
    h=mm*.0005
    off=R.passive_ring(f,n,R.RON,R.CAP,False,h)
    def effective(missing):
        on=np.ones(n,bool);on[list(missing)]=False
        return R.passive_ring(f,n,R.RON,R.CAP,on,h)-off
    seq=[0,n//2,n//4,3*n//4]
    fixed=[effective(seq[:j]) for j in range(5)]
    for j in range(1,5):yield 'single',j,fixed[j]
    for j in range(1,5):
        yield 'double',j,.5*(fixed[(j+1)//2]+fixed[j//2])
    yield 'dispersed',2,.5*(fixed[1]+effective([n//2]))


def run():
    start=perf_counter()
    for d in (LEGAL,HIDDEN):d.mkdir(parents=True,exist_ok=True)
    history()
    obs=[];protocol=[];online=[]
    for n,dut in itertools.product((16,64),range(15)):
        seed,noise,cases=archived(n,dut)
        for ghz,mm,k in itertools.product((4,5,6),(4,8,12),(1,2)):
            f=ghz*1.e9
            group=f'tma_n{n}_d{dut:02d}_f{ghz}_l{mm:02d}_k{k}'
            y,M,u=circuit(n,f,k,mm,seed)
            sig=R.BASE_NOISE/np.sqrt(6./(5+k))
            e=sig*np.stack([noise[name] for name in NAMES[:-1] if not (k==1 and name=='diag2')])
            et=sig*noise['target']
            measure=lambda T,ys:np.stack([R.action(T,Y) for Y in ys])+e
            w=measure(M,y);target=R.action(M,u)+et
            reuse=bool(ghz==6 and mm==12 and cases)
            if reuse:
                prev=cases[k]
                for old,new in zip(('declared','raw','target_wave','true_frame','true_delta'),(y,w,target,M,u)):
                    assert norm(prev[old]-new)<1.e-10,(group,old,norm(prev[old]-new))
                y,w,target,M,u=(prev[q] for q in ('declared','raw','target_wave','true_frame','true_delta'))
            h=np.diag(np.geomspace(.34,1.48,n).astype(complex))
            R.edge(h,0,n-1,.16-.04j)
            hc=h.copy();R.edge(hc,0,1,.16-.04j)
            hbank=np.stack((h,hc))
            declared=[y];waves=[w];targets=[target];frames=[M]
            def rec(tag,iy,iw,it,kind='nominal',ff=0,faults=0,report='known',ib=0):
                oid=group+'__'+tag
                oid_parent=f'array_n{n}_f6_dut{dut:02d}'
                online.append(dict(observation_id=oid,group=group,iy=iy,iw=iw,it=it,seed=7209+2*dut))
                protocol.append(dict(observation_id=oid,group=group,n=n,dut=dut,frequency_ghz=ghz,length_mm=mm,
                                k=k,states=k+5,condition=kind,ff=ff,faults=faults,report=report,ib=ib,it=it,
                                parent=oid_parent,sigma=sig,reused=int(reuse)))
                obs.append(dict(dataset='tmtt_active_array_20261213',object_id=f'array{n}_dut{dut}',
                         observation_id=oid,version=f'wide_{k}_finite_{tag}',path='legal/'+group+'.npz',
                         parent_or_note=f'{oid_parent} 同名状态噪声。{ghz} GHz，{mm} mm，{4+k}+1，{tag}。'))
            rec('base',0,0,0)
            if ghz==6 and mm==4 and dut in STRESS:
                for j,ff in enumerate(SWEEP,1):
                    T=xtalk(M,ff,f)
                    targets.append(R.action(T,u)+et);frames.append(T);waves.append(measure(T,y))
                    label=f'{ff:g}'.replace('.','p')+'ff'
                    rec('shared_'+label,0,j,j,'shared',ff,ib=j)
                    rec('moved_'+label,0,0,j,'moved',ff)
                for kind,num,B in fault_bridges(f,n,mm):
                    yp=y.copy();yp[-1]=B
                    wp=w.copy();wp[-1]=R.action(M,B)+e[-1]
                    declared.append(yp);waves.append(wp)
                    for declared_name in ('known','stale'):
                        iy=len(declared)-1 if declared_name=='known' else 0
                        rec(kind+str(num)+'_'+declared_name,iy,len(waves)-1,0,kind,
                                  faults=num,report=declared_name)
            held=np.stack([[R.action(T,u+H) for H in hbank] for T in frames])
            save(LEGAL/(group+'.npz'),dict(loads=np.stack(declared),waves=np.stack(waves),
                 target=np.stack(targets),heldloads=hbank))
            save(HIDDEN/(group+'.npz'),dict(frames=np.stack(frames),u=u,noise=e,target_noise=et,held=held))
        print(n,dut,len(online),round(perf_counter()-start,2),flush=True)
    assert len(obs)==len({r['observation_id'] for r in obs})==1180
    write(LEGAL/'index.csv',online)
    write(HERE/'conditions.csv',protocol)
    write(HERE/'OBSERVATIONS.csv',obs)


if __name__=='__main__':run()
