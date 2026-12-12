"""Post-seal evaluation against both independently integrated 34-mode grids."""
from order import *
from score import test,res
def extra(name):
    with np.load(BASE/'24/vault'/(name+'.npz')) as z:x=z['x'];xs=z['xs']
    phi,lam=basis(24,4)
    f=phi.reshape(3*len(xs),-1)
    mat=f.T@(np.repeat(xs,3)[:,None]*f)
    S,H,_=measure(FREQ,lam,mat)
    b,hb,_=measure(FREQ,lam,0*mat)
    idx=['shell','hollow','gap'].index(name.split('_')[0])
    noise=np.random.default_rng(193919+idx)
    noisy=lambda z:z+NOISE*(noise.normal(size=z.shape)+1j*noise.normal(size=z.shape))/np.sqrt(2.)
    return dict(x=x,xs=xs,b=b,hb=hb,S=S,H=H,sn=noisy(S),hn=noisy(H),mat=mat)
def main():
    rows=[];shift=[];arr={}
    for name in CASES:
        e=extra(name)
        (ROOT/'24_cut/vault').mkdir(exist_ok=True,parents=True)
        np.savez_compressed(ROOT/'24_cut/vault'/(name+'.npz'),**e)
        with np.load(BASE/'32_cut/vault'/(name+'.npz')) as z:w=dict(z)
        with np.load(BASE/'32/vault'/(name+'.npz')) as z:v=dict(z)
        for label,s in [('order_at_32',v),('mesh_at_high',e)]:
            shift.append(dict(case=name,type=label,
              train=res(s['S'][:-1],w['S'][:-1],w['b'][:-1]),
              H1=res(s['H'][:-1],w['H'][:-1],w['hb'][:-1]),
              H2=res(s['S'][-1],w['S'][-1],w['b'][-1])))
        packet=BASE/'32_cut/legal'/(name+'.npz')
        for method in METHODS:
            p=ROOT/'fits'/(name+'_'+method+'.npz')
            with np.load(p) as z:
                idx=int(z['idx']);x=z['x'];xs=z['xs']
                assert hashlib.sha256(packet.read_bytes()).hexdigest()==str(z['sha'])
            op=(Fit if method=='Mismatch' else high_fit)(np.load(packet)['data'])
            arr[p.stem]=x
            trace=list(csv.DictReader(p.with_suffix('.csv').open()))
            assert np.array_equal(x,xs[idx]) and xs.min()>=-1e-9 and xs.max()<=12+1e-9
            assert float(trace[idx]['train'])==min(float(r['train']) for r in trace if int(r['in_time']))
            for ref,z in [('32_cut',w),('24_cut',e)]:
                a=test(x,op,z)
                if ref=='32_cut':
                    assert abs(a['fitn']-float(trace[idx]['train']))<1e-8
                rows.append(dict(case=name,method=method,reference=ref,wall=trace[-1]['sec'],idx=idx,
                    selected_s=trace[idx]['sec'],audits=len(trace),cpu=trace[-1]['cpu'],
                    max_res=max(float(t['residual']) for t in trace),stop='time' if trace[-1]['in_time']=='0' else trace[-1]['reason'],**a))
    save_csv(ROOT/'scores.csv',rows)
    save_csv(ROOT/'shift.csv',shift)
    np.savez_compressed(ROOT/'estimates.npz',**arr)
    print('Scored',len(rows),flush=True)
if __name__=='__main__':main()
