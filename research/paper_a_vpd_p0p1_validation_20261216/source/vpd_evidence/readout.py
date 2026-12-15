"""Separate endpoint replay on the full seven-frequency physical operator after prediction lock."""
from compare import *
from audit import stats,fields
from contract import specimens,basename,oid
from objects3 import metadata,project
from time import perf_counter

def records(label,b):
    if label=='bands':
        items=[];truth=[];ids=[];families=[]
        for j in range(4):
            i=1+j+(b%2)*4
            with np.load(A/'truth_bands'/('g%d.npz'%i)) as p:
                ix=p['band_ix'][b//2]
                spec=json.loads(str(p['meta']))
                truth.append(dict(x=p['x'],T=p['T'][ix],T0=p['T0'][ix],f=p['f'][ix]))
            ids.append('vpd_g%02d_B%d_F16'%(i,1+b//2))
            items.append((i,300,spec['peak'],60))
            families.append(spec['family'])
    else:
        src='phase' if label=='phase' else 'primary'
        q,items=list(specimens(src))[b]
        truth=[dict(np.load(ROOT/src/(basename(*r)+'.npz'))) for r in items]
        families=[metadata(i)['family'] for i,_,_,_ in items]
        ids=[oid(src,b,j,'F16') for j in range(len(items))]
    return items,truth,ids,families

def read_pred(label,b,m,cap):
    p=entry(label,b,m)
    r=dict(np.load(p))
    info=json.loads(p.with_suffix('.json').read_text())
    ts=r['clock'][:,2]
    assert cap==r['cap'] and (np.diff(ts)>=0).all() and r['error'].max()<=1.e-7
    sel=ts<=cap
    rows=np.arange(r['x'].shape[0])
    k=r['raw'][sel].argmin(0)
    np.testing.assert_array_equal(k,r['idx'])
    np.testing.assert_array_equal(r['states'][k,rows],r['x'])
    np.testing.assert_array_equal(r['raw'][k,rows],r['train'])
    return r,info
def grade(label):
    n,k,cap=dims(label)
    for b in range(BATCHES[label]):
        for m in ARMS[label]:assert entry(label,b,m).exists(),(label,b,m)
    out=A/('grade_'+label);out.mkdir(parents=True,exist_ok=True)
    rows=[];costs=[];pathrows=[]
    old=None
    for b in range(BATCHES[label]):
        items,vault,ids,families=records(label,b)
        f=vault[0]['f'];q=items[0][1]
        packet_raw=np.load(packet(label,b))['S']
        if old!=(q,tuple(f)):
            old=(q,tuple(f))
            sy=System([build(n,q,f=f)],f)
        for m in ARMS[label]:
            r,info=read_pred(label,b,m,cap)
            t0=perf_counter()
            ts=r['clock'][:,2];sel=(ts<=cap)
            # A matched count and a matched clock sensitivity. Never select by clean waves.
            pts=[('final',sel)]
            if label in ('primary','currents','bands'):
                pts.extend([('t%d'%w,sel&(ts<=w)) for w in [3,8,20]])
                pts.extend([('k%d'%k,sel&(np.arange(len(ts))<k)) for k in [10,30,60]])
            cache={}
            for tag,mask in pts:
                if not mask.any():continue
                jstar=r['raw'][mask].argmin(0)
                key=tuple(jstar)
                x=r['states'][jstar,np.arange(len(items))]
                if key not in cache:
                    pred,err=fields(sy,rt(x))
                    cache[key]=(pred,err)
                else:pred,err=cache[key]
                train=np.array([norm(cal(u[:-1])-s)/norm(s-cal(v['T0'][:-1])) for u,s,v in zip(pred,packet_raw,vault)])
                np.testing.assert_allclose(train,r['raw'][jstar,np.arange(len(items))],atol=3e-6,rtol=5e-6)
                if tag=='final':
                    np.savez_compressed(out/('b%02d_%s.npz'%(b,m)),T=pred,replay=train,error=err)
                for j,(item,k0) in enumerate(zip(items,jstar)):
                    i,qi,e,s=item
                    z=stats(x[j],pred[j],vault[j],item)
                    z.update(oid=ids[j],obj=i,family=families[j],batch=b,row=j,eps=e,snr=s,q=q,method=m,
                        band=1+b//2 if label=='bands' else 3,view=tag,chosen=k0,stage=int(r['clock'][k0,0]),
                        step=int(r['clock'][k0,1]),time_best=ts[k0],replay=train[j],train=r['raw'][k0,j],residual=err[j],
                        calls=int(mask.sum()),wall=float(r['wall']),last=int(r['clock'][sel][-1,0]),stop=r['stop'][j],
                        peak=info['peak'][j] if m=='Probe' else '',order=''.join(map(str,np.argsort(info['order'][j])+1)) if m=='Adaptive' else '',
                        initial=float(r['states'][0,j].mean()))
                    (rows if tag=='final' else pathrows).append(z)
            costs.append(dict(method=m,batch=b,wall=info['wall'],cap=cap,common_setup=info['setup'],device=info['device'],io=info['io'],
               peak_mb=info['mb'],replay_wall=perf_counter()-t0,total=len(ts),paid=int(sel.sum()),excess=max(0,ts[-1]-cap),
               last=int(r['clock'][sel][-1,0]),step=int(r['clock'][sel][-1,1]),max_err=r['error'].max(),stop=r['stop'][0]))
        print('graded',label,b,len(rows),flush=True)
    save_csv(out/'results.csv',rows)
    save_csv(out/'timing.csv',costs)
    if pathrows:save_csv(out/'prefix.csv',pathrows)
if __name__=='__main__':
    for part in sys.argv[1:]:grade(part)
