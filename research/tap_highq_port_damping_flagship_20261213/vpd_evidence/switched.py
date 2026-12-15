"""Rerun the hardware rows with pure VPD. The historical hardware rows used Split."""
from compare import *
from contract import arms
from fit import prepare
from audit import fields,stats
from readout import records
def path(b,s):return A/'switched'/('b%02d_%s.npz'%(b,s))
def obsf(b,s):return trainfile('hardware',b,s)
def fit():
    folder=path(0,'F4').parent;folder.mkdir(parents=True,exist_ok=True)
    with np.load(obsf(0,'F4')) as p:f=p['f']
    sync();t0=time();sy=calibrated(300,f,8);sync()
    meta=dict(device=t.cuda.get_device_name() if DEVICE=='cuda' else 'cpu',setup=time()-t0,torch=t.__version__)
    (folder/'machine.json').write_text(json.dumps(meta))
    for b in range(3):
        for _,size in arms('hardware',b):
            p=path(b,size)
            if p.exists():continue
            if DEVICE=='cuda':t.cuda.reset_peak_memory_stats()
            sync();t0=time()
            with np.load(obsf(b,size)) as r:
                assert np.array_equal(r['f'],sy.f)
                task=prepare(sy,r['S'],size)
            tr=Trial(task,cap=45)
            tr.entered=t0
            tr.run('Port',steps=10,tv=.0016,peak=12.)
            tr.save(p.with_suffix('.tmp.npz'))
            p.with_suffix('.tmp.npz').replace(p)
            print('sealed',p.name,round(tr.wall,3),tr.stop[0],len(tr.log),flush=True)
            del tr
def grade():
    for b in range(3):
        for _,size in arms('hardware',b):assert path(b,size).exists()
    result=[]
    for b in range(3):
        items,vault,ids,fams=records('primary',b)
        if b==0:
            f=vault[0]['f'];sy=System([build(8,300,f=f)],f)
            train=calibrated(300,f[:-1],8)
        for _,size in arms('hardware',b):
            p=path(b,size)
            with np.load(p) as r:
                sel=r['clock'][:,2]<=r['cap']
                assert np.all(np.diff(r['clock'][:,2])>=0) and r['error'].max()<=1e-7
                ix=r['raw'][sel].argmin(0)
                np.testing.assert_array_equal(ix,r['idx'])
                x=r['states'][ix,np.arange(4)]
                np.testing.assert_array_equal(x,r['x'])
                meas=prepare(train,np.load(obsf(b,size))['S'],size)
                raw=meas.raw(State(train,rt(x),2))[0].cpu().numpy()
                np.testing.assert_allclose(raw,r['train'],atol=3e-6,rtol=5e-6)
                pred,res=fields(sy,rt(x))
                for j,item in enumerate(items):
                    z=stats(x[j],pred[j],vault[j],item)
                    result.append(dict(obj=item[0],batch=b,method='VPD',layout=size,
                        oid=ids[j].replace('F16','A20' if size=='Join' else size),chosen=ix[j],
                        stage=r['clock'][ix[j],0],replay=raw[j],train=r['train'][j],error=res[j],wall=float(r['wall']),
                        stop=r['stop'][j],steps=sel.sum(),**z))
    save_csv(path(0,'F4').parent/'switched.csv',result)
if __name__=='__main__':
    (fit if sys.argv[1]=='fit' else grade)()
