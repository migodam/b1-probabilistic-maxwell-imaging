"""Device and fault transfer study. Every case retains the original receiver noise."""
from sources import *
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import chi2
import traceback
def variants():
    return dict(nominal={},contact=dict(contact=-.25),isolation35=dict(iso=35.),isolation50=dict(iso=50.),
         **{f'{k}{i:+d}':{k:(.5 if k=='cap' else 0)+(.5 if k=='cap' else 1)*i/100} for i in [-5,-2,2,5] for k in ['parallel','cap']},
         combined=dict(contact=-.25,iso=35.,parallel=.05,cap=.475))
def faultset():
    return ['nominal','C_15','BC_15','ABC_15','all_15','ABC_sweep','common_tail','common_time']+['shift'+str(v) for v in [-.75,-.5,-.25,-.1,-.02,.02,.1,.25,.5,.75,1.]]
def base(name):
    return next(k for k in json.loads((O/'blind/vault/key.json').read_text()) if k['name']==name)
def fabricate(key,name,mode):
    des=base(name)['design'];n=des['ports'];q=board_api.circuit(des,True)
    feed=ct.feed(F,n,2)
    if key=='mems':
        true=fixture(F,n,True,**variants()[mode])
        clean=board_api.receive(true,feed,q)
    else:
        true=board_api.board(n,online=True)
        clean=board_api.receive(true,feed,q)
        if mode.startswith('shift') or mode=='common_time':
            delta=.25 if mode=='common_time' else float(mode[len('shift'):])
            f=np.clip(F+25e6*delta,F[0],F[-1])
            v=board_api.receive(fullbank(f,n,True),ct.feed(f,n,2),board_api.circuit(des,True,frequency=f))
            if mode=='common_time':clean=v
            else:clean[-1]=v[-1]
        elif mode=='common_tail':
            tail=2j*np.pi*F[:,None,None]*50*.2e-12*np.eye(n)
            clean=board_api.receive(true,feed,q+tail)
        elif mode!='nominal':
            left={'C_15':7,'BC_15':6,'ABC_15':5,'all_15':0,'ABC_sweep':5}[mode]
            clean[left:,slice(None) if mode=='ABC_sweep' else 79]*=np.exp(1j*np.pi/12)
    return clean+SIGMA*board_api.fresh_noise(clean,des['seed'])
def work(job):
    key,name,mode=job;folder=O/key
    wave=fabricate(key,name,mode)
    file=folder/'legal'/(name+'_'+mode+'.npz');save(file,wave=wave)
    for tag in (['nominal','matched'] if key=='mems' and mode!='nominal' else ['nominal']):
        dest=folder/'pred'/(file.stem+'_'+tag+'.npz')
        if dest.exists() and dest.with_suffix('.json').exists():continue
        try:
            known=characterize(fixture(F,wave.shape[-1],False,**(variants()[mode] if tag=='matched' else {}))) if key=='mems' else None
            a,meta=calibrate('downstream',wave=wave,fixture=known,controls=False)
        except Exception as e:
            traceback.print_exc();a=dict(status='error');meta=dict(exception=repr(e))
        save(dest,**a);dump(dest.with_suffix('.json'),meta)
        print(dest.stem,a['status'],flush=True)
def score(key):
    rows=[];folder=O/key
    assert (folder/'sealed.json').exists()
    from score import DENSE
    for p in sorted((folder/'pred').glob('*.npz')):
        tag=p.stem.split('_')[-1];name=p.stem[:3];mode=p.stem[4:-len(tag)-1]
        wave=np.load(folder/'legal'/(name+'_'+mode+'.npz'))['wave']
        des=base(name)['design'];n=des['ports']
        u,v=[board_api.circuit(des,k,frequency=DENSE*1e9) for k in (True,False)]
        with np.load(p) as z:
            row=dict(name=name,condition=mode,characterization=tag,status=str(z['status']))
            if row['status']!='error':
                row.update(jumps=z['jump'].sum(),drop=z['drop'].sum(),shift=z['shift'],cpu=z['time'][1],wall=z['time'][0])
                row.update(repeat=repeat_guard(wave),alarm=bool(z['jump'].any() or z['drop'].any() or z['shift']))
            if row['status']=='ok':
                y=evaluate(z,DENSE)
                e=100*norm(y-u)/norm(u-v)
                row.update(dense=e.max(),sample=e[::100].max(),sse=float(z['sse_mix'])/json.loads(p.with_suffix('.json').read_text())['N'])
                row.update(issue=int(not row['repeat'] and row['sse']<=2))
            rows.append(row)
    wcsv(key+'.csv',rows)
def repeat_guard(wave):
    n=wave.shape[-1]
    delta=wave[5]-wave[0]
    # Diagonal CN(0,2 sigma²) and off-diagonal CN(0,sigma²). Frobenius counts off-diagonal twice.
    return bool((norm(delta)**2/SIGMA**2).max()>chi2.isf(.001/len(delta),n*(n+1)))
def main():
    todo=[]
    for key in ['multi','mems']:
        modes=list(variants()) if key=='mems' else faultset()
        todo.extend([(key,name,m) for name in ['T01','T07'] for m in modes])
    with ProcessPoolExecutor(3) as pool:list(pool.map(work,todo))
    for key in ['multi','mems']:
        d=O/key
        dump(d/'sealed.json',sorted(p.name for p in (d/'pred').glob('*.npz')))
        score(key)
if __name__=='__main__':main()
