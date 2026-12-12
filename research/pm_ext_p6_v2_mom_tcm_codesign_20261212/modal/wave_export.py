"""One-time repair for early bundles that exported a whitened matrix in reconT."""
from prediction import *
import hashlib
def run():
    start=now()
    failed={};details=[]
    for path in sorted(DATA.glob('*_main_*_[0-9]*.npz')):
        with np.load(path) as a:
            if a['reconT'].shape==(36,):continue
            data=dict(a)
        old=data['reconT']
        assert old.shape==(72,125)
        count=4 if path.name.startswith(('D_','E_')) else 3
        known=np.vstack([data['JH'].real,data['JH'].imag])*(.1*np.sqrt(125)/(d.SIG*np.sqrt(count)))
        assert rel(old,known)<1e-14
        failed[path.stem]=old
        f=int(path.stem.split('_')[-1])/1000
        idx=data['order']
        B=data['coupling'][idx]
        D=B/(1+1j*data['lam'][idx,None])
        def waves(L,P):
            delta=L-data['source'][0]
            small=np.eye(12)+delta[:,:,None]*(B.T@D)[None]
            right=np.broadcast_to(2*np.sqrt(50)*P,(len(L),12,P.shape[1]))
            amp=D[None]@np.linalg.solve(small,right)
            s=np.eye(P.shape[1])[None]-np.sqrt(50)*((P.T@B.T)[None]@amp)
            return s[:,*np.triu_indices(P.shape[1])].ravel()
        S=waves(data['source'],d.PA)
        H=waves(np.full((1,12),d.rest(f)),d.PB)
        assert rel(S,data['reconS'])<1e-13 and rel(H,data['T'])<1e-9
        details.append(dict(file=path.name,old_sha=hashlib.sha256(old.tobytes()).hexdigest(),
                  err_prevs_JH=rel(old,known),A_replay=rel(S,data['reconS']),H_direct=rel(H,data['T'])))
        data['reconT']=H
        tmp=path.with_suffix('.rewrite.npz')
        np.savez_compressed(tmp,**data)
        os.replace(tmp,path)
    if failed:
        np.savez_compressed(DATA/'legacy_export.npz',**failed)
        table('legacy_export.csv',details)
        save('legacy_export_cost.json',cost(start))
if __name__=='__main__':run()
