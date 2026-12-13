"""Cascades with measured or independently simulated DUT. Scores never feed estimation."""
from sources import *
from calibration import _embed
import traceback
from score import zeros
def extrap(y,p,x):
    from scipy.interpolate import interp1d
    return interp1d(p,y,axis=0)(x)
def solve_real(key):
    t=tick()
    f,s=record(key);ids=sample(f,key);h=f[ids];n=2
    train=np.zeros(len(f),bool);train[ids]=True
    # Keep both directions unchanged for the full model in classical.py.
    ref=sym(s);q=cy(ref);u=q[ids]
    feed=wires(key,h,ids)
    wire=fullbank(h,n,True)
    clean=board_api.receive(wire,feed,u)
    wave=clean+SIGMA*board_api.fresh_noise(clean,131218)
    known=characterize(fullbank(h,n,False))
    prof=prepare(wave,known,DEFAULT)
    abc=tick()-t
    y=np.stack([board_api.wave(feed,wire[HOLD[k]],u+extra) for k,extra in external_loads(h,n).items()])
    out=dict(key=np.array(key),f=f,raw=s,reciprocal=ref,ids=ids,wave=wave,feed=feed,held=y)
    rows=[];poles=[];meta={}
    def held(U):
        Y=[]
        for label,delta in external_loads(h,n).items():
            i=STATES.index(HOLD[label])
            row=[]
            for j,(loc,_) in enumerate(prof[0]):
                emb=tuple(b[0] for b in loc.blocks)
                row.append(loc.chart.apply(known[0][j,i]+_embed(emb,U[j]+delta[j])-_embed(emb,U[j])))
            Y.append(row)
        return np.stack(Y)
    def score(kind,pred,values):
        err=100*rel(pred,q);w=cy(pred)
        test=norm(w-s)
        row=dict(**values,method=kind,Y_sample=err[train].max(),Y_hold=err[~train].max(),
              Y_median=np.median(err),S_sample=norm(w-ref)[train].max(),S_hold=norm(w-ref)[~train].max(),
              rawS_hold=test[~train].max(),rawS_median=np.median(test[~train]),X=100*rel(held(pred[ids]),y).max())
        rows.append(row);out[kind]=pred
    fghz=f/1e9;dense=np.linspace(fghz[0],fghz[-1],14001);out['dense_f']=dense
    for method in ['physical','mapped']:
        x=fghz if method=='physical' else bw(fghz,fghz)
        grid=dense if method=='physical' else bw(dense,fghz)
        arr,d=calibrate('downstream',wave=wave,fixture=known,profile=prof,f_ghz=x[ids])
        meta[method]=d
        info=dict(device=key,total=len(f),train=len(ids),lo=fghz[0],hi=fghz[-1],status=arr['status'],drop=arr['drop'].sum(),jump=arr['jump'].sum(),shift=arr['shift'],
               nonrec=norm(s-swap(s)).max(),sigma=np.linalg.svd(ref,compute_uv=False).max(),above=int((np.linalg.svd(ref,compute_uv=False)[:,0]>1).sum()),
               cost_first=abc[1],extra=arr['time'][1],wall=abc[0]+arr['time'][0])
        if arr['status']!='ok':rows.append(dict(**info,method=method));continue
        if method=='physical':
            for a in ['local','band']:score(a,extrap(arr[a],h,f),info)
        best=int(weights(arr).argmax())
        info.update(order=int(arr['orders'][best]),weight=weights(arr)[best],sse_per_N=float(arr['sse_mix']/d['N']))
        score(method,evaluate(arr,x),info)
        out[method+'_dense']=evaluate(arr,grid)
        out[method+'_pre']=evaluate(arr,x,pre=True)
        for i,u0 in arr.items():out[method+'__'+i]=u0
        roots=arr['p'+str(best)];coef=arr['c'+str(best)]
        for ch in [0,1,2]:
            for category,pts in [('pole',roots),('zero',zeros(coef,roots,ch))]:
                for p in pts:
                    if p.imag<0:continue
                    coords=[p]
                    if method=='mapped':
                        a=(4*fghz[-1]-.5*fghz[0])/(fghz[-1]**2-fghz[0]**2)
                        b=fghz[0]*(a*fghz[0]-.5)
                        coords=np.roots([a,-p,b])
                    for v in coords:
                        poles.append(dict(key=key,model=method,type=category,upper=ch,real=v.real,imag=abs(v.imag),mapped_root_re=p.real,mapped_root_im=p.imag))
    save(O/'external'/(key+'.npz'),**out);dump(O/'external'/(key+'.json'),meta)
    return rows,poles
def run():
    result=[];roots=[]
    for key in [*MEASURED,'EM-line','EM-bent']:
        try:
            rows,p=solve_real(key);result+=rows;roots+=p
            for z in rows:print(key,z['method'],z['status'],z.get('Y_hold'),z.get('S_hold'),z['drop'],flush=True)
        except Exception as e:
            traceback.print_exc();result.append(dict(device=key,status=repr(e)))
        wcsv('external.csv',result);wcsv('roots.csv',roots)
if __name__=='__main__':run()
