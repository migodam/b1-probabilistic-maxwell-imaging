"""C2 development: four-real-parameter port motion, two identical cycles."""
from rfcore import *
from scan import ORDERS,fit
from scipy.linalg import expm,expm_frechet
from scipy.optimize import least_squares
basis=-1j*np.array([[[1,0],[0,0]],[[0,0],[0,1]],[[0,1],[1,0]],[[0,1j],[-1j,0]]])
def motion(Y):
    x=Y[:,:6].reshape(-1,2,2);b=Y[:,6:].reshape(-1,2,2)
    def product(a):return np.einsum('a,aij->ij',a,basis)
    def fun(a):
        R=expm(product(a));z=R@x@R.T-b
        return np.ascontiguousarray(z).view(float).ravel()
    def jac(a):
        K=product(a);R=expm(K)
        dif=np.stack([expm_frechet(K,h,compute_expm=False) for h in basis])
        J=dif[:,None]@x@R.T
        return np.ascontiguousarray(J+t(J)).view(float).reshape(4,-1).T
    result=least_squares(fun,np.zeros(4),jac=jac,max_nfev=15)
    K=product(result.x);rate=np.linalg.norm(K,2)*180/np.pi*5/6
    shift=np.stack([expm((5.5-i)/6*K) for i in range(12)])
    return shift@Y@t(shift),K,rate,np.sqrt(np.mean(fun(result.x)**2)),result.nfev
def run():
    a=read('drift.csv');rows=[]
    for r in a:
        if r['method']!='single':continue
        name=r['id'];z=unpack(D/'legal'/(name+'.npz'))
        tic=tick()
        Y,K,rate,rms,steps=motion(z['repeat'])
        val,h,train=fit(Y,ORDERS['repeat'],'repeat',z['hold'])
        wall,cpu=tick()-tic
        save(D/'pred'/('speed_'+name+'.npz'),K=K,U=val,h=h,train=train)
        rows.append(dict(id=name,key=r['key'],mode=r['mode'],degree=float(r['degree']),rate=rate,rms=rms,nfev=steps,
                       alert=int(rate>.1),wall=wall,cpu=cpu))
    (D/'speed_locked.json').write_text(json.dumps(rows))
    for r in rows:
        v=unpack(D/'pred'/('speed_'+r['id']+'.npz'));truth=unpack(D/'truth'/(r['key']+'.npz'))
        r.update(scores(v['U'],truth['q'],v['h'],truth['hold']))
        r['single_fail']=1-int(next(rr for rr in a if rr['id']==r['id'] and rr['method']=='single')['pass'])
        r['pass']=int(r['med']<=1.5 and r['wave_med']<=1.)
    write('speed.csv',rows)
if __name__=='__main__':run()
