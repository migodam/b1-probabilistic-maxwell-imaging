"""Small production ensemble, paired electromagnetic derivatives, no inversion per lot."""
import design as d,acquire,hardware as h,instrument as ins,model
from design import np,la
def metrics(a,arm,f,seed=None):
    if seed is None:
        l,ix,w,t=h.config(arm,f);phi=np.ones((20,4))
    else:l,ix,w,t,phi=ins.circuit(arm,f,'tol100',seed)
    s,i=h.drive(a[0],l,ix)
    J=d.jac(a[1],i*t*phi[:,None],a[-1])*np.repeat(np.sqrt(w),10)[:,None]
    return d.real(J)*.1*np.sqrt(512)/h.SIG
def lot(i,nom):
    rows=[]
    for m,arms in [('S1',['S1']),('S2',['S2','S3'])]:
        st=d.clock()
        g=acquire.profiles(m,1.,2026121307+i*2)
        mats={k:[] for k in arms}
        for f in h.FS:
            box=d.Box(g,f)
            a=(*box.fields(8),box.q)
            for arm in arms:mats[arm].append(metrics(a,arm,f,2026121308+2*i))
            del box
        for arm in arms:
            J=np.vstack(mats[arm])
            odd=J.reshape(len(J),64,8)
            odd=((odd[:,:,:4]-odd[:,:,7:3:-1])/np.sqrt(2)).reshape(len(J),-1)
            sv=la.svdvals(J);so=la.svdvals(odd)
            rows.append(dict(lot=i,arm=arm,n1=sum(sv>=1),nodd=sum(so>=1),n2=sum(sv>=2),rel=d.rel(J,nom[arm]),**d.runtime(st)))
            st=d.clock()
    return rows
if __name__=='__main__':
    nom={}
    for arm in ['S1','S2','S3']:
        nom[arm]=np.vstack([metrics(model.model(ins.metal(arm),f),arm,f) for f in h.FS])
    rows=[]
    for i in range(12):
        rows.extend(lot(i,nom)); print(i,[k['n1'] for k in rows[-3:]],flush=True)
        d.table(d.DATA/'lots.csv',rows)

