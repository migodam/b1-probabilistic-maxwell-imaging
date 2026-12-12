"""Optional independent, single-threaded tail of the already checkpointed 32^3 readout."""
from b_replay import (RUN,OUT,np,CPU128,FREQ,inventory,readout32,record,perf_counter,process_time,traceback)
def tail():
    paths=inventory()
    # Progressing in reverse only after the original pass has made all 16^3 checkpoints.
    # Keep a buffer. No helper is needed when doing a fresh serial replay.
    with np.load(RUN/'legal/design.npz') as fixture:gamma=fixture['gamma']
    assert all((OUT/'checkpoints'/(k+'.npz')).exists() or (OUT/(k+'.npz')).exists() for k in paths)
    t,c=perf_counter(),process_time()
    op=CPU128(32,FREQ[-1])
    record('setups',dict(n=32,worker='tail',wall_s=perf_counter()-t,cpu_s=process_time()-c))
    done=[];faults=[]
    try:
        for name,origin in list(paths.items())[::-1][:18]:
            target=OUT/(name+'.npz')
            stage=OUT/'checkpoints'/(name+'.npz')
            if target.exists() or not stage.exists():continue
            if len(list((OUT/'checkpoints').glob('*.npz')))<7:break
            # Claim the checkpoint, restore if interrupted. The original driver skips claimed entries.
            working=stage.with_suffix('.claimed')
            temporary=OUT/(name+'.pending.npz')
            start,clock=perf_counter(),process_time()
            try:
                stage.rename(working)
                readout32(origin,working,temporary,op,gamma)
                with np.load(working,allow_pickle=False) as a,np.load(temporary,allow_pickle=False) as b:
                    for k in a.files:np.testing.assert_array_equal(a[k],b[k])
                assert not target.exists()
                temporary.replace(target)
                working.unlink();done.append(name)
                print(name,'32^3',round(perf_counter()-start,3),'s',flush=True)
            except BaseException:
                if working.exists() and not stage.exists():working.rename(stage)
                faults.append(name)
                record('failures',dict(key=name,n=32,error=traceback.format_exc(),wall_s=perf_counter()-start,cpu_s=process_time()-clock))
                raise
    finally:
        record('runs',dict(new={16:0,32:len(done)},worker='tail',names=done,failures=faults,wall_s=perf_counter()-t,cpu_s=process_time()-c))
if __name__=='__main__':tail()
