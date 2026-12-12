"""Replay three additional pre-existing noisy measurements per DUT with no retuning."""
import sys, json
from time import perf_counter, process_time
from concurrent.futures import ProcessPoolExecutor
import a_run as a
from a_run import IDS, ROOT, CASES, EVIDENCE, parent, np, SIGMA
from dense_audit import truth, direct

BASE=a.WORK.parent/'repeat'
RAW=BASE/'legal'
P4=ROOT/'.artifacts/pm_ext_p4_noise_norm_bae_20261212/c_freq/in'
EXP=[o for o in IDS if 'matched_1x' in o]
TASKS=[(obs,r) for r in (1,2,3) for obs in IDS]
def route(obs,r):
    n=int(obs[5])
    if obs in EXP:
        return obs+f'__p4cf_thermal{r}',P4/f'{EXP.index(obs)}.npz','waves',r+3
    j=int(obs[10])
    if r<3:
        seed=[60191,70301][r-1]
        return (f'pmr3c09_n{n}_dut{j}__branch_0.5_1x_seed{seed}',
                parent.ARCHIVE/f'branch_noise_{n}p_dut{j}_{seed}_1x.npz','legal_raw_wave',None)
    o=obs.split('__')[0]+'__fresh_noise_1x'
    return o,CASES/o/'raw.npz','legal_raw_wave',None

def prepare():
    RAW.mkdir(parents=True,exist_ok=True)
    rows=[]
    for obs,r in TASKS:
        key,path,field,ix=route(obs,r)
        file=RAW/(key+'.npz')
        if not file.exists():
            with np.load(path) as z:
                wave=z[field] if ix is None else z[field][ix]
            assert wave.shape==(8,141,int(obs[5]),int(obs[5]))
            np.savez_compressed(file,legal_raw_wave=wave)
        rows.append(dict(parent=obs,repeat=r,id=key,source=str(path.relative_to(ROOT)),field=field,index=ix))
    parent.write_csv(EVIDENCE/'repeat_sources.csv',rows)

def fit(pair):
    obs,r=pair
    key=route(obs,r)[0]
    a.WORK=BASE
    output=BASE/'predictions'/(key+'.npz')
    if output.exists():return
    wall,cpu=perf_counter(),process_time()
    with np.load(RAW/(key+'.npz')) as z:
        wave=z['legal_raw_wave']
    n=wave.shape[-1]
    board=parent.board(n)
    setup=perf_counter()-wall
    start=process_time()
    e=parent.estimate(n,board,wave,.5,SIGMA,common_covariance=True)
    e.update(input_board_s=setup,cpu_parent_s=process_time()-start)
    a.read_local=lambda k:e
    a.fit(key)
    a.fit(key,True)
    arrays={k:e['methods']['third_arm_'+k+'_gls'] for k in ('local','band')}
    for phase,label in [('seal','vf'),('extended','adaptive')]:
        with np.load(BASE/phase/(key+'.npz')) as z:
            arrays[label]=z['third_arm_vf_pr']
            arrays[label+'_pre']=z['third_arm_vf_pre']
            arrays[label+'_order']=int(z['selected'])
    np.savez_compressed(output,**arrays,wall=perf_counter()-wall,cpu=process_time()-cpu)

def score():
    assert (BASE/'sealed.json').exists()
    rows,spread=[],[]
    methods=['local','band','vf','adaptive','vf_pre','adaptive_pre']
    for obs in IDS:
        with np.load(CASES/obs/'raw.npz') as z:
            q=z['offline_target_q']
            den=np.linalg.norm(q-z['offline_background_q'],axis=(1,2))
            clean=z['offline_clean_wave']
        f=np.linspace(.5,4.,14001)
        y,b=truth(obs,1e9*f)
        with np.load(a.WORK/'scores'/(obs+'.npz')) as z:
            samples={k:[z['third_arm_'+k+'_q']] for k in ('local_gls','band_gls','adaptive_pr')}
        for r in (1,2,3):
            key=route(obs,r)[0]
            with np.load(RAW/(key+'.npz')) as z:
                ratio=np.linalg.norm(z['legal_raw_wave']-clean)/np.sqrt(clean.size)/SIGMA
                assert .55<ratio<1.15, (key,ratio)
            m=json.loads((BASE/'extended'/(key+'.json')).read_text())['meta']
            with np.load(BASE/'predictions'/(key+'.npz')) as z:
                row=dict(obs=obs,repeat=r,id=key,noise_ratio=ratio,total_wall=float(z['wall']),cpu=float(z['cpu']),
                         local_s=m['local_s'],band_s=m['local_band_s'],adaptive_s=m['local_s']+m['model_select_s'],
                         vf_order=int(z['vf_order']),adaptive_order=int(z['adaptive_order']),trigger=m['extension_triggered'])
                for k in methods:
                    row[k]=float(np.max(100*np.linalg.norm(z[k]-q,axis=(1,2))/den))
                for k in samples:samples[k].append(z[k.split('_')[0]])
            with np.load(BASE/'extended'/(key+'.npz')) as z:
                row['adaptive_dense']=float(np.max(100*np.linalg.norm(direct(z,f)-y,axis=(1,2))/np.linalg.norm(y-b,axis=(1,2))))
            rows.append(row)
        for key,seq in samples.items():
            z=np.stack(seq)
            diff=z-z.mean(0)
            norm2=lambda v:np.linalg.norm(v,axis=(-2,-1))**2/den**2
            var=norm2(diff).mean()
            bias=norm2(z.mean(0)-q).mean()
            total=norm2(z-q).mean()
            np.testing.assert_allclose(var+bias,total,rtol=1e-9)
            spread.append(dict(obs=obs,method=key,scatter_pct=100*np.sqrt(var),mean_error_pct=100*np.sqrt(bias),
                               total_rms_pct=100*np.sqrt(total)))
    parent.write_csv(EVIDENCE/'repeat.csv',rows)
    parent.write_csv(EVIDENCE/'scatter.csv',spread)
    for k in methods+['adaptive_dense']:
        a1=np.array([r[k] for r in rows]).reshape(12,3)
        print(k,(a1<=5).sum(0),int(sum(a1.max(1)<=5)),a1.max())
if __name__=='__main__':
    if sys.argv[1]=='fit':
        prepare()
        (BASE/'predictions').mkdir(exist_ok=True)
        start=perf_counter()
        with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(fit,TASKS))
        files=[route(*pair)[0]+'.npz' for pair in TASKS]
        assert all((BASE/'predictions'/f).exists() for f in files)
        (BASE/'sealed.json').write_text(json.dumps(dict(files=files,wall=perf_counter()-start),indent=2))
    elif sys.argv[1]=='score':score()
    else:raise ValueError('specify fit or score')
