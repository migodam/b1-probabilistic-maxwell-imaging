"""Offline separation of the ideal spectral perturbation bound and observed-signal proof."""
from common_rf import *
from numpy.linalg import norm,eigvalsh


def lap(A):return np.diag(A.sum(1))-A


def run():
    rows=[]
    with (HERE/'results.csv').open() as fp:
        scored={r['observation_id']:r for r in csv.DictReader(fp)}
    for obs,dut,f in records():
        with np.load(LEGAL/(obs+'.npz')) as z:base=dict(z)
        with np.load(RUN/'truth'/(obs+'.npz')) as z:D=z['frame'][64:,64:]/np.sqrt(2.)
        with np.load(PRED/(obs+'.npz')) as z:
            for idx,(g,m,y,w,target,loads) in enumerate(conditions(base)):
                C=z[f'{idx}_C'];L=z[f'{idx}_L']
                true=np.sign(np.real(np.sum(D.conj()*L,axis=0)))
                W=C*true[:,None]*true
                physical=base['bridge_y'][2] if g=='stale' else y[-1]
                ideal=(physical*y[-1].conj()).real
                np.fill_diagonal(ideal,0)
                assert np.min(ideal)>=0.
                disconnected=g in ('split','stale')
                gap=0. if disconnected else eigvalsh(lap(ideal))[1]
                err=max(abs(eigvalsh(lap(W-ideal))))
                pass_gap=bool(gap>err)
                positive=not disconnected and np.all(W[ideal>0]>0)
                oid=view(obs,g,m)
                r=scored[oid]
                if pass_gap or positive:assert int(r['dp_global']) and int(r['dp_strict'])
                rows.append(dict(observation_id=oid,graph=g,mult=m,dut=dut,frequency_ghz=f,
                           ideal_gap=gap,lap_error=err,gap_pass=int(pass_gap),positive_edges=int(positive),
                           label_all=int(int(r['label_agreement'])==64),dp_reference=r['dp_global'],
                           dp_strict=r['dp_strict']))
    write(HERE/'spectral.csv',rows)
    for g in GRAPHS:
        for f in FREQ:
            a=[r for r in rows if r['graph']==g and r['frequency_ghz']==f]
            print(g,f,*[sum(r[k] for r in a) for k in ('gap_pass','positive_edges','label_all')],
                  np.median([r['ideal_gap'] for r in a]),np.median([r['lap_error'] for r in a if r['mult']==1]))

if __name__=='__main__':run()
