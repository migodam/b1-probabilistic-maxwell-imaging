"""Replay the sealed material endpoints using the parent SciPy convolution, no SIMD patch."""
import os,time,sys,collections
from concurrent.futures import ProcessPoolExecutor
from settings import RUN,EV,SOURCE,np,write_json,load_states,coded,FIT_FREQS
from reconstruct import fixtures,estimate
from contract import FREQUENCIES
from io_utils import read,save,relative
def prepare():
    global model,gamma
    model=fixtures(12,held=True)
    with np.load(SOURCE/'legal/design.npz') as design:
        gamma=np.array([load_states(design['codes'],f) for f in FREQUENCIES])
def replay(row):
    tic,cpu=time.perf_counter(),time.process_time()
    cap=int(row['cap'])
    file=row['key']+'.npz'
    with np.load(RUN/('pred' if cap==16 else 'long')/file) as t:
        y,h1,h2,res,wall,mvp=estimate(t['x'].ravel(),model,gamma)
        with np.load(RUN/'legal'/file) as z:
            train=np.stack([coded(s,load_states(z['codes'],f)) for s,f in zip(y,FIT_FREQS)])
        r={'key':row['key'],'cap':cap,'replay_residual':res,'mvp':mvp}
        for wave,arr in [('h1',h1),('h2',h2),('s_fit',y),('train_pred',train)]:
            r[wave+'_max_abs']=np.max(np.abs(t[wave]-arr))
            r[wave+'_rel_l2']=relative(arr,t[wave])
        r['stage_counts']=' '.join(map(str,t['stage_nfev']))
        r['stage_limits']=sum(t['stage_status']==0)
        previous=t['trial_cost'][t['trial_bands']==4][:-8]
        r['last8_drop']=1-t['objective']/min(previous) if len(previous) else ''
        if cap==40:
            with np.load(RUN/'pred'/file) as p:
                n=len(p['trial_cost'])
                r['max_cost_diff']=np.max(abs(t['trial_cost'][:n]-p['trial_cost']))
                r['x8_diff']=np.max(abs(t['x8']-p['x8']))
                r['unchanged_history']=np.array_equal(t['trial_accepted'][:n],p['trial_accepted'])
                r['extra_drop']=1-t['objective']/p['objective']
        r.update(cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-tic)
        return r
def main():
    tic=time.perf_counter()
    extra='--extra' in sys.argv
    tag='additional_endpoints' if extra else 'endpoint_checks'
    rows=read(EV/'additional.csv') if extra else read(EV/'objects.csv')+read(EV/'long.csv')
    with ProcessPoolExecutor(int(os.environ.get('WORKERS',3)),initializer=prepare) as pool:
        out=[]
        for i,r in enumerate(pool.map(replay,rows)):
            out.append(r)
            if i%40==0:print(i+1,r['h1_rel_l2'],r['h2_rel_l2'],time.perf_counter()-tic,flush=True)
    save(EV/(tag+'.csv'),out)
    long=[r for r in out if r['cap']==40]
    summary=dict(n=len(out),seconds=time.perf_counter()-tic,worker_cpu_s=sum(r['cpu_s'] for r in out),
        all_prefix_flags_equal=all(r['unchanged_history'] for r in long),
        cost_max_abs=max(r['max_cost_diff'] for r in long),x8_max_abs=max(r['x8_diff'] for r in long),
        median_extra_drop=np.median([r['extra_drop'] for r in long]),
        stage_limits=int(sum(r['stage_limits'] for r in out)),
        **{k:float(max(r[k] for r in out)) for k in out[0] if k.endswith(('_max_abs','_rel_l2','residual'))})
    print(summary)
    write_json(EV/(tag+'.json'),summary)
if __name__=='__main__':main()
