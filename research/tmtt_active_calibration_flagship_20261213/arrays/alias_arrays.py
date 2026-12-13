"""Construct physically passive (when checked) per-frequency ambiguity witnesses offline."""
from array_paths import *
from score_arrays import predict,decode,rel,sym,connected_components
from numpy.linalg import norm,eigvalsh
import parent_rf as rf
from itertools import groupby


def run():
    info={r['observation_id']:r for r in read(HERE/'conditions.csv')}
    chosen=[r for r in read(LEGAL/'index.csv') if info[r['observation_id']]['condition'] in ('moved','single','double')
        and info[r['observation_id']]['report']=='known']
    evid=[]
    for g,views in groupby(chosen,key=lambda r:r['group']):
        d=load(LEGAL/(g+'.npz'));truth=load(HIDDEN/(g+'.npz'))
        for row in views:
            oid=row['observation_id'];p=info[oid]
            n=int(p['n']);dut=int(p['dut']);f=float(p['frequency_ghz'])*1.e9
            rng=np.random.default_rng(71000+100*n+dut)
            y0=rf.make_dut(n,rng,0.);ya=rf.make_dut(n,rng,.09)
            feed=rf.background_matrix(f,n);background=predict(feed,y0)
            U=truth['u'];M=truth['frames'][0];j=int(row['it']);Mt=truth['frames'][j]
            assert rel(predict(feed,ya)-background,U)<1.e-8
            loads=d['loads'][int(row['iy'])]
            adj=abs(loads[-1])>1e-10;np.fill_diagonal(adj,False)
            num,idx=connected_components(adj,directed=False)
            original=predict(Mt,U)
            if p['condition']=='moved':
                other=M
                alt=sym(decode(M,original))
            elif num>=2:
                flip=np.where(idx==idx[1],-1.,1.)
                assert flip[0]==1 and flip[1]==-1
                other=M*np.tile(flip,2)
                alt=U*flip[:,None]*flip
            else:continue
            # Invert the shared DUT feed, then re-forward the symmetric raw DUT.
            port=decode(feed,background+alt);rep=sym(port)
            pass_margin=eigvalsh((rep+rep.conj().T)/2)[0]
            check=predict(feed,rep)-background
            assert rel(check,alt)<1e-8
            predicted=predict(other,check)
            h=np.stack([predict(other,check+load) for load in d['heldloads']])
            reference=truth['held'][j]
            std=max(rel(predict(other,y),predict(M,y)) for y in loads)
            ok=rel(predicted,original)
            assert max(std,ok)<1e-8
            out=dict(observation_id=oid,n=n,dut=dut,k=int(p['k']),condition=p['condition'],ff=p['ff'],
                  faults=p['faults'],components=num,delta_separation_pct=rel(check,U),dut_separation_pct=rel(rep,ya),
                  reciprocity_pct=rel(port,port.T),passivity_min=pass_margin,passive=int(pass_margin>0),
                  standard_wave_pct=std,target_wave_pct=ok,h_pct=rel(h[0],reference[0]),cross_pct=rel(h[1],reference[1]),
                  h_rms_sigma=norm(h[0]-reference[0])/n/float(p['sigma']),
                  cross_rms_sigma=norm(h[1]-reference[1])/n/float(p['sigma']))
            evid.append(out)
    assert len(evid)==220
    write(HERE/'aliases.csv',evid)
    print(len(evid),'ambiguities,',sum(r['passive'] for r in evid),'passive DUTs')

if __name__=='__main__':run()
