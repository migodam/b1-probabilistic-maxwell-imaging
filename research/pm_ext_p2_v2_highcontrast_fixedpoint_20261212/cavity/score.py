"""Offline only. No candidate selection from these columns."""
from model import *
import hashlib
def res(a,b,blank):
    return norm(a-b)/norm(b-blank)
def metrics(x,xref):
    I=xref>=.30
    J=x>=.30
    e=x-xref
    return dict(rel=norm(e)/norm(xref),inside=norm(e[I])/norm(xref[I]),
      outside=norm(e[~I])/np.sqrt((~I).sum()),iou=(I&J).sum()/(I|J).sum(),
      vol=J.sum()/I.sum(),peak=float(x.max()),true_peak=float(xref.max()))
def test(x,op,w):
    v=(x@op.v).reshape(op.k,op.k)
    S,H,audit=measure(FREQ,op.lam,v)
    if H.shape!=w['H'].shape:raise ValueError()
    m=metrics(x,w['x'])
    for key,pred,truth,blank,noisy in [
        ('fit',S[:-1],w['S'][:-1],w['b'][:-1],w['sn'][:-1]),
        ('H1',H[:-1],w['H'][:-1],w['hb'][:-1],w['hn'][:-1]),
        ('H2',S[-1],w['S'][-1],w['b'][-1],w['sn'][-1])]:
        m[key]=res(pred,truth,blank)
        m[key+'n']=res(pred,noisy,blank)
        m[key+'tot']=norm(pred-noisy)/norm(noisy)
        m[key+'sigma']=norm(pred-noisy)/np.sqrt(pred.size)/NOISE
    m['pass']=int(m['rel']<.5 and m['iou']>.5 and max(m['H1'],m['H2'])<.3)
    return m
def grade(path,sources=('24',),do_trace=False):
    rows=[];history=[];arr={}
    for p in sorted(path.glob('*_*.npz')):
        name,method=p.stem.rsplit('_',1)
        with np.load(p) as z:
            idx=int(z['idx']);x=z['x'];xs=z['xs']
            packet=BASE/'24'/'legal'/(name+'.npz')
            assert hashlib.sha256(packet.read_bytes()).hexdigest()==str(z['sha'])
            op=Fit(np.load(packet)['data'])
            arr[p.stem]=x
        track=list(csv.DictReader(p.with_suffix('.csv').open()))
        t=np.array([float(r['sec']) for r in track])
        tr=np.array([float(r['train']) for r in track])
        good=np.array([bool(int(r['in_time'])) for r in track])
        assert np.all(np.isfinite(xs)) and xs.min()>=-1e-9 and xs.max()<=12+1e-9
        assert np.array_equal(x,xs[idx]) and np.min(tr[good])==tr[idx]
        for source in sources:
            with np.load(BASE/source/'vault'/(name+'.npz')) as load:w={k:load[k] for k in load.files}
            arr[name+'_ref'+source]=w['x']
            stats=test(x,op,w)
            if source=='24':
                assert abs(stats['fitn']*norm(w['sn'][:-1]-w['b'][:-1])/norm(op.obs-op.physical(op.v[:,0]*0))-tr[idx])<1e-7
            row=dict(case=name,method=method,reference=source,selected=idx,audits=len(t),wall=t[-1],
                selected_s=t[idx],cpu=track[-1]['cpu'],stop=('timeout' if not good[-1] else track[-1]['reason']),
                max_res=max(float(r['residual']) for r in track),time_audit=sum(float(r['audit_s']) for r in track),
                **stats)
            rows.append(row)
            if source=='24':
                print(p.stem,*(round(float(stats[k]),4) for k in ('rel','iou','fit','H1','H2','pass')))
                if do_trace:
                    for ii,(xx,r) in enumerate(zip(xs,track)):
                        history.append(dict(case=name,method=method,**(r|test(xx,op,w))))
    save_csv(path/'scores.csv',rows)
    if do_trace:
        save_csv(path/'history.csv',history)
        np.savez_compressed(path/'endpoints.npz',**arr)
if __name__=='__main__':grade(BASE/sys.argv[1],tuple(sys.argv[2:] or ['24']),True)
