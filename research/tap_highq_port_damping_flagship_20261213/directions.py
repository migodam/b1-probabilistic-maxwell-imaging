"""Offline differential test; no labels or hidden data enter the inverse process."""
from field import *
from objects3 import project,score
def cosine(a,b):
    return (np.vdot(a,b).real/(norm(a)*norm(b)))
def dr(L,T):
    return np.linalg.solve(np.eye(M)-1j*L*T,T)
def inspect(files,path,n=N,side=ROI,stop=0):
    row=[];terms=[]
    refs=[dict(np.load(f)) for f in files]
    f=refs[0]['f'][:stop or None];q=float(refs[0]['q'])
    x0=np.full(n**3,.025)
    for fi,raw in enumerate(cavity(n,q,side,f)):
        C=match(raw)
        T,Z,_,_=solve(C,x0,loss(f)[fi])
        T=T[:M];B=C[-1][:M,:M]
        for r in refs:
            truth=r['x'];dx=project(truth,n).ravel()-x0
            assert abs(side-r['side'])<1e-12
            target=r['T'][fi,:M];dT=Z.T@((loss(f)[fi]*dx.repeat(3))[:,None]*Z)
            for h in [0,.5,1.5,3,6,12,24,48,96,192]:
                L1=np.linalg.inv(np.eye(M)-1j*h*T)
                d=L1@dT@L1
                e=dr(h,target)-dr(h,T)
                W=Z@L1
                g=(loss(f)[fi]*(W@e.conj()*W).reshape(-1,3,M).sum((1,2))).real
                assert abs(g@dx-np.vdot(d,e).real)<=1.e-9*(1+norm(e)*norm(d))
                row.append(dict(idx=int(r['idx']),peak=int(r['peak']),q=q,f=f[fi],ratio=f[fi]/fc,h=h,
                   tangent=cosine(d,e),gradient=cosine(g,dx),rem=norm(d-e)/norm(e),
                   relstep=norm(d)/norm(e),slope=np.vdot(d,e).real/norm(e)**2,
                   gain=norm(e)/norm(target-T),pred_norm=norm(dr(h,T)),data_norm=norm(dr(h,target)),normG=norm(C[0])))
        print('checked',round(f[fi]/fc,3),flush=True)
    save_csv(path,row)
if __name__=='__main__':
    from collect import bundle
    inspect(sorted((ROOT/'explore').glob('d*.npz')),ROOT/'flip/angle.csv')
    bundle('flip')
