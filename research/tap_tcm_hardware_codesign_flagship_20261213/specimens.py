"""Run in acquisition only. Seed drawn once; never imported by estimator."""
from pathlib import Path
import numpy as np,secrets
from scipy.spatial.transform import Rotation
from design import DATA
def make(seed,with_order=False):
    r=np.random.default_rng(seed)
    p=(np.indices((64,64,64)).reshape(3,-1).T+.5)/32-1
    out=[]
    def rad(q,c,a,m=2):
        return np.sum(np.abs((q-np.asarray(c))/a)**m,1)**(1/m)
    for j in range(8):
        kind=j//2
        q=(p-r.uniform(-.142,.142,3))@Rotation.random(random_state=r).as_matrix()/r.uniform(.94,1.04)
        # compact graded interfaces in normalized object coordinates
        def body(t,w=.25):return np.clip(.5+(1-t)/w,0,1)
        if kind==0:
            shell=body(rad(q,0,[.71,.62,.55],2+j*.7))
            core=body(rad(q,[.17,-.10,.08],[.34,.29,.31]))
            x=shell*r.uniform(.82,1.16)+core*r.uniform(.58,1.16)
        if kind==1:
            outer=body(rad(q,0,[.68,.62,.53],2.35+1.1*(j-2)))
            void=body(rad(q,[.07,-.05,.05],[.335,.315,.282],2.3),.29)
            x=r.uniform(1.,1.57)*outer*(1-void)
        if kind==2:
            left=body(rad(q,[-.434,-.055,.06],[.336,.434,.43],2.6))
            right=body(rad(q,[.414,.11,-.09],[.33,.366,.441]))
            third=body(rad(q,[-.01,-.485,-.309],[.212,.207,.216])) if j==5 else 0.
            x=np.maximum.reduce([left*r.uniform(.94,1.49),right*r.uniform(.98,1.68),np.zeros(len(p))+third*1.25])
        if kind==3:
            u,v,w=q.T
            warped=np.column_stack([u-.14*np.sin(5*v),v+.11*np.cos(6*w),w+.19*np.sin(4*u+v)])
            lobe=rad(warped,0,[.67,.42,.536],2.5)
            ridge=rad(q,[.24,.32,-.01],[.32,.34,.41],2.8)
            x=np.maximum(body(lobe),body(ridge))*r.uniform(1.16,1.58)*(1+.23*np.sin(4*w-3*v+j))
        out.append(x.reshape(16,4,16,4,16,4).mean((1,3,5)))
    order=r.permutation(8)
    X=np.array(out)[order]
    return (X,order) if with_order else X
if __name__=='__main__':
    root=DATA/'offline';root.mkdir(exist_ok=True)
    file=root/'seed.txt'
    if not file.exists():file.write_text(str(secrets.randbits(63))+'\n')
    x=make(int(file.read_text()))
    dest=root/'blind.npz'
    if dest.exists():np.testing.assert_array_equal(x,np.load(dest)['x'])
    else:np.savez_compressed(dest,x=x,ids=['tap13_%02d'%i for i in range(1,9)])
    print('Eight synthetic specimens frozen in the offline acquisition directory.')

