"""Separate scoring of saved four-port estimates."""
from coded_model import *
from score import metrics,res,hashlib
def main(root=BASE/'coded',profiles=('Fixed','Cycle'),constructor=Codes):
    rows=[];curves=[];allx={}
    for setup in profiles:
        codes=constructor(setup=='Cycle')
        for p in sorted((root/setup/'fits').glob('*.npz')):
            name,method=p.stem.rsplit('_',1)
            source=root/setup/'24/legal'/(name+'.npz')
            with np.load(p) as z:
                assert str(z['sha'])==hashlib.sha256(source.read_bytes()).hexdigest()
                op=CodedFit(np.load(source)['data'],setup=='Cycle')
                x=z['x'];idx=int(z['idx']);xs=z['xs']
            history=list(csv.DictReader(p.with_suffix('.csv').open()))
            assert np.array_equal(x,xs[idx]) and np.isfinite(xs).all()
            assert float(history[idx]['train'])==min(float(r['train']) for r in history if int(r['in_time']))
            key=dict(setup=setup,case=name,method=method)
            S,H,audit=measure(FREQ,op.lam,(x@op.v).reshape(op.k,op.k))
            S,H,r=codes.physical(S,H)
            S=upper(S)
            allx[setup+'_'+p.stem]=x
            for n in ('24','32'):
                with np.load(root/setup/n/'offline'/(name+'.npz')) as z:d={q:z[q] for q in z.files}
                stats=metrics(x,d['x'])
                for lab,pred,t,b,noisy in [('fit',S[:-1],d['S'][:-1],d['b'][:-1],d['sn'][:-1]),
                    ('H1',H[:-1],d['H'][:-1],d['hb'][:-1],d['hn'][:-1]),
                    ('H2',S[-1],d['S'][-1],d['b'][-1],d['sn'][-1])]:
                    stats[lab]=res(pred,t,b)
                    stats[lab+'n']=res(pred,noisy,b)
                    stats[lab+'tot']=norm(pred-noisy)/norm(noisy)
                    stats[lab+'sigma']=norm(pred-noisy)/np.sqrt(pred.size)/NOISE
                if n=='24':
                    assert abs(stats['fitn']-float(history[idx]['train']))<1e-8
                    for xx,z in zip(xs,history):
                        curves.append(dict(**key,**(z|metrics(xx,d['x']))))
                stats['pass']=int(stats['rel']<.5 and stats['iou']>.5 and max(stats['H1'],stats['H2'])<.3)
                rows.append(dict(**key,reference=n,audits=len(history),selected=idx,wall=history[-1]['sec'],
                    cpu=history[-1]['cpu'],selected_s=history[idx]['sec'],load_check=r,**stats))
    save_csv(root/'scores.csv',rows)
    save_csv(root/'history.csv',curves)
    np.savez_compressed(root/'estimates.npz',**allx)
    print('scored',len(rows))
if __name__=='__main__':main()

