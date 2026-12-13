"""Uniform tail bound over every common-Q value in [30,80] for each action."""
from ceiling import *
def bound(bins=24):
    start=d.clock()
    projector=np.load(DATA/'S1_certificate.npz')['V']
    k=projector.shape[1]
    step=(1/30.-1/80.)/bins
    xx=1/80.+(np.arange(bins)+.5)*step
    rows=[]
    for f in h.FS:
        z,e,q=load('S1',f)
        W=dyads(e,q)
        W-=W@projector@projector.T
        # Return to full symmetric coefficient matrix, Frobenius norm over both index orders.
        magnitude=np.sqrt(np.sum(abs(W)**2*np.where(S==T,1.,2.)[:,None]))
        tail=la.qr(W.conj().T,mode='r')[0][:78].conj().T
        for j,x in enumerate(xx):
            l,ix=h.states(f,h.CODES,0,Q=1./x)
            V=np.linalg.inv(z[None]+np.eye(12)*l[:,:,None])
            I=2*np.sqrt(50)*V[:,:,h.ACTIVE]
            G=V*l[:,None,:].imag
            # ||G||_2 <= sqrt(||G*G||_F), no truncation.
            gramG=G.conj().transpose(0,2,1)@G
            rho=.5*step*np.sqrt(np.linalg.norm(gramG,axis=(1,2)))
            assert rho.max()<1
            i2=np.linalg.eigvalsh(I.conj().transpose(0,2,1)@I)[:,-1]
            inflation=magnitude*i2*(1/(1-rho)**2-1)
            center=np.concatenate([np.linalg.norm(mixers(b)@tail,axis=(1,2)) for b in np.array_split(I,24)])
            cap=(center+inflation)**2
            a=int(cap.argmax())
            rows.append(dict(GHz=f,bin=j,Qlo=1/(x+.5*step),Qhi=1/(x-.5*step),
                         x=x,code=a,rho_max=rho.max(),max_center=max(center),
                         center=center[a],inflation=inflation[a],WR=magnitude,
                         bound=cap[a]))
        print(f,max(row['bound'] for row in rows if row['GHz']==f),flush=True)
    d.table(DATA/'Q_continuous.csv',rows)
    maxima=[max(row['bound'] for row in rows if row['GHz']==f) for f in h.FS]
    total=k+h.K*sum(maxima);free=k+h.K*len(h.FS)*max(maxima)
    result=dict(k=k,bins=bins,by_tone=maxima,raw=total,cap=int(np.floor(total+1e-6)),
                free=free,free_cap=int(np.floor(free+1e-6)),**d.runtime(start))
    d.dump(DATA/'Q_continuous.json',result)
    print(result,flush=True)
if __name__=='__main__':
    kernel();bound()

