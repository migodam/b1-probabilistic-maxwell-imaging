"""Offline generator. No material access from the online fit."""
from scope import *
import acquire,gc,csv
os.environ['PB_SCR']=str(SCR/'lots_fast')
os.environ['PB_OUT']=str(SCR/'lots_fast')
sys.path.insert(0,str(HERE.parent))
from fast import FastBox
BASE=70620100
COHORT='pb_tangent_assemblies_20261213'
def make():
    X,ids=acquire.truth('confirm')
    path=DATA/'lots'
    path.mkdir(exist_ok=True)
    rows=[]
    times=[]
    for j,uid in enumerate(ids):
        ge=BASE+2*j;el=ge+1
        g=acquire.profiles('S2',1.,ge)
        assert d.clearance(g)>0
        row=dict(dataset=COHORT,object_id=str(uid),observation_id=f'{uid}/paperB/S2/lot{j+1:02d}/2700-3000-3150-3500_K20/fit',
                 version='S2 原驻留，独立装配，1968 RWG，16³→8³',path='projection/data/lots/legal.npz',
                 parent_or_note=f'y[{j}]，材料与噪声为 confirm 同件，几何与电路使用新种子 {ge}/{el}')
        rows.append(row)
        for f in h.FS:
            p=path/f'lot{j+1:02d}_{round(f*1000)}.npz'
            if not p.exists():
                st=d.clock()
                box=FastBox(g,f)
                z,err,rec=acquire.fields(box,X[j:j+1],True)
                info=d.runtime(st)
                assert max(err[0],rec[0])<1.e-9
                dest=p.with_suffix('.tmp.npz')
                np.savez_compressed(dest,uid=uid,f=f,geom=json.dumps(g),gs=ge,es=el,z=z[0],blank=box.zp,
                                    err=err[0],recip=rec[0],**info)
                dest.replace(p)
                print(j+1,f,info,flush=True)
                del box
                gc.collect()
            a=np.load(p)
            times.append(dict(id=uid,f=f,geo=ge,el=el,**{k:float(a[k]) for k in ['err','recip','sec','cpu','MiB']}))
            d.table(path/'acquisition.csv',times)
    d.table(path/'observations.csv',rows)
    st=d.clock()
    y=np.empty((8,4,20,10),complex)
    for j in range(8):
        for k,f in enumerate(h.FS):
            a=np.load(path/f'lot{j+1:02d}_{round(f*1000)}.npz')
            cfg=ins.circuit('S2',f,'tol100',int(a['es']))
            y[j,k]=ins.received(a['z'],cfg)-ins.received(a['blank'],cfg)
    w=np.array([h.config('S2',f)[2] for f in h.FS])
    rng=np.random.default_rng(13122029)
    noise=h.SIG*(rng.standard_normal(y.shape)+1j*rng.standard_normal(y.shape))/np.sqrt(w[None,:,:,None])
    np.savez_compressed(path/'legal.npz',y=y+noise)
    d.dump(path/'pack.json',d.runtime(st))
if __name__=='__main__':make()
