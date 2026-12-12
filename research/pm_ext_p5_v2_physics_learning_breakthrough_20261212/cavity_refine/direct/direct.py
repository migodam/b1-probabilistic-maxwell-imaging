"""Independent strong-anchor control. Only configuration and output paths differ."""
from pathlib import Path
import os,sys,itertools
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent))
import common
# Configure paths and schedule before importing the solvers that share this contract.
common.HERE=folder
common.OUT=Path(os.getenv('P5_DIRECT_OUT',common.OUT/'direct'))
common.OUT.mkdir(exist_ok=True,parents=True)
common.ARMS=('C0','D','B')
common.NA=3
common.NPOINTS=18
common.SCHEDULE=tuple(itertools.permutations(common.ARMS))
from formal import *

def independent():
    if (OUT/'materials.json').exists():raise FileExistsError('Choose a new output directory')
    start,p0=clock(),cpu()
    spec=lock()
    assert spec['beta']==0. and spec['penalty']==8.
    assert ARMS==('C0','D','B') and set(itertools.permutations(ARMS))==set(SCHEDULE)
    setup=build()
    print('SETUP',setup,flush=True)
    x=np.empty((6,NA,216));u=np.empty((6,NA,1728))
    fit_wave=np.empty((6,NA,20,4,4),complex)
    rows=[];records=[];qps=[];nets=[]
    for i,obj in enumerate(IDS):
        for arm in SCHEDULE[i]:
            j=ARMS.index(arm)
            load0=os.getloadavg()[0]
            try:
                a,b,y,r,tr,qp,nn=fit(i,arm,setup,spec)
            except Exception as error:
                write_json(OUT/'failure.json',dict(object_id=obj,arm=arm,error=repr(error),
                           elapsed=clock()-start,at_epoch_s=epoch()))
                raise
            x[i,j]=a;u[i,j]=b;fit_wave[i,j]=y
            r['load_at_start']=load0
            rows.append(r);records+=tr;qps+=qp;nets.append(nn)
    assert len(rows)==NPOINTS and np.isfinite(x).all() and np.isfinite(u).all() and np.isfinite(fit_wave).all()
    assert (x[:,:3]==x[:,:1]).all(), 'The independently recomputed means differ'
    save_npz(OUT/'materials.npz',dict(ids=IDS,arms=ARMS,x=x,u=u,fit=fit_wave,
             axes=np.stack(model(6).axes),axes_fine=np.stack(model(12).axes)))
    save_csv(HERE/'trajectory.csv',records);save_csv(HERE/'quadratics.csv',qps);save_csv(HERE/'guidance.csv',nets)
    receipt=as_json(dict(**setup,ids=IDS,arms=ARMS,lock=spec,rows=rows,complete=True,at_epoch_s=epoch(),
        python=platform.python_version(),platform=platform.platform(),scipy=scipy.__version__,numpy=np.__version__,
        torch=str(torch.__version__),machine=platform.machine(),torch_threads=torch.get_num_threads(),
        actual_fit_batch_s=clock()-start,actual_fit_batch_cpu_s=cpu()-p0))
    write_json(OUT/'materials.json',receipt)
    t,c=clock(),cpu()
    s1=np.empty((6,NA,14,14),complex);s2=np.empty((6,NA,12,12),complex)
    for i,obj in enumerate(IDS):
        for arm in reversed(SCHEDULE[i]):
            j=ARMS.index(arm)
            row=next(r for r in receipt['rows'] if r['object_id']==obj and r['arm']==arm)
            ts,cs=clock(),cpu()
            s1[i,j],s2[i,j],details=bare(u[i,j])
            row.update(bare_s=clock()-ts,bare_cpu=cpu()-cs,**details)
            print('BARE',i,arm,round(row['bare_s'],3),flush=True)
    save_npz(OUT/'bare.npz',dict(ids=IDS,arms=ARMS,s1=s1,s2=s2,
        z_h1_empty=model(12,'h1')._feed,z_h2_empty=model(12,'h2')._feed))
    receipt.update(bare_at_epoch_s=epoch(),actual_bare_batch_s=clock()-t,actual_bare_batch_cpu_s=cpu()-c,
                   max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(OUT/'bare.json',as_json(receipt))
    print('BARE SEALED',NPOINTS,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        mode=sys.argv[1]
        if mode=='fit':independent()
        elif mode=='assemble':
            import assemble
            assemble.run()
        elif mode=='precision':
            import check_precision
            check_precision.run()
        elif mode=='verify':
            sys.path.insert(0,str(folder.parent))
            import verify
            assert Path(verify.__file__).resolve()==folder.parent/'verify.py'
            verify.run()
        else:raise ValueError(mode)
