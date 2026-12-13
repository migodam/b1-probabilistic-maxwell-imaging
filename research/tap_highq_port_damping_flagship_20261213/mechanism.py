"""Empty 3D resonance, exact compressed full Green spectra, passive transient and feed examples."""
from field import *
from package import archive
def overlap():
    pos,h,d=ports()
    return (2*h**1.5/np.sqrt(np.prod(L))*np.prod(np.sin(np.pi*pos[:,:2]/L[:2])*np.sinc(h[:,None]/(2*L[:2])),axis=1)*(d==2))[:M]
def cavity_line():
    pos,h,d=ports()
    u=overlap()
    rows=[];spectra=[]
    for q in [30,100,300,1000]:
        f=fc*np.array([.6,.7,.82,.95,.997,1,1.022,1.067,1.10,1.185,1.246])
        for r,A in zip(f/fc,cavity(3,q,f=f)):
            T=A[-18:-2,-18:-2]+np.eye(M)/3
            z=r**-2-1-1j/q
            Z=T-np.outer(u,u)/z
            for h in [0.,.1,.6,1.6,3.1,6.1,12.1,20.1,48.1,1000.]:
                A0=np.linalg.inv(np.eye(M)-1j*h*Z)
                c=u@A0@u
                width=1/q+h*c.real
                assert width>=1/q-1e-13
                line=np.outer(A0@u,A0@u)/(z-1j*h*c)
                signal=np.linalg.solve(np.eye(M)-1j*h*T,T)
                gap=norm(A0@Z+line-signal)/norm(signal)
                assert gap<1.e-8
                rows.append(dict(q=q,ratio=r,h=h,blank=norm(signal),line=norm(line),half=width,shift=h*c.imag,
                        drive=u@u,offdiag=norm(signal-np.diag(signal.diagonal())),identity=gap))
                if not (abs(r-1)<1e-5 or abs(r-1.022)<1e-5):continue
                G=match(A,h)[0]
                eig=np.linalg.eigvals(G)
                alpha=1+.004j/r
                s=norm(G,2)
                for chi in (3,5,8,11):
                    for beta in (0,1,6):
                        factor=chi/(1+beta*chi)
                        rho=factor*max(abs(alpha*eig+beta))
                        spectra.append(dict(q=q,ratio=r,h=h,chi=chi,beta=beta,op=s,rho=rho))
        print('Ewald',q,flush=True)
    save_csv(ROOT/'physical/width.csv',rows)
    save_csv(ROOT/'physical/radius.csv',spectra)
def transient():
    I=np.eye(4);q=500;chi=10;beta=.6
    Y=[0.,4/9,.60+.5j,2.]
    rows=[]
    for y in Y:
        H=np.diag([0.,0.,-.7,-.8]);H[0,1]=H[1,0]=.2
        W=np.diag([1.,0.,.0625,0.]);a=y/(1+.25*y)
        P=H-1j*(I/(2*q)+a*W)
        G=.05*np.linalg.inv(P)
        T=(G+beta*I)*(chi/(1+chi*beta))
        rho=max(abs(np.linalg.eigvals(T)))
        v=I
        for j in range(49):
            rows.append(dict(y=str(y),k=j,norm=norm(v,2),rho=rho,half=min(-np.linalg.eigvals(P[:2,:2]).imag)))
            v=v@T
    save_csv(ROOT/'physical/transient.csv',rows)
def mesh():
    rows=[]
    for j in range(1,5):
        a=np.load(ROOT/f'explore/d{j}.npz');b=np.load(ROOT/f'meshdev/d{j}.npz')
        k=[np.argmin(abs(a['f']-v)) for v in b['f']]
        rows.append(dict(idx=-j,all=norm(b['T']-a['T'][k])/norm(b['T']-b['T0']),
           train=norm(b['T'][:-1,:M]-a['T'][k][:-1,:M])/norm((b['T']-b['T0'])[:-1,:M])))
    save_csv(ROOT/'physical/devmesh.csv',rows)
    test=[]
    for n in [8]:
        from objects3 import project
        f=b['f'];x=project(b['x'],n).ravel()
        for i,(A,C,alpha) in enumerate(zip(cavity(n,300,f=f,level=1),build(n,300,f=f),loss(f))):
            T,r=direct(A,x,alpha)
            V,_,_,err=solve(C,x,alpha)
            W,_,_,_=solve(match(A),x,alpha)
            test.append(dict(n=n,i=i,current=r,field=err,same=norm(W-T)/norm(T),diff=norm(V-T)/norm(T)))
            print('independent check',i,test[-1]['diff'])
    save_csv(ROOT/'physical/samegrid.csv',test)
if __name__=='__main__':
    transient();cavity_line();mesh();archive('physical')

