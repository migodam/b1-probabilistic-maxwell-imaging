"""Bare cavity, constant volume, TE011/101 center-dipole response vs analytic poles."""
from common import *

def pole_fit(t,y,power):
    # y(t)= polynomial + residue / (t-pole), t measured relative to PEC.
    s=.004
    t=t/s
    Y=y/np.max(abs(y))
    D=np.column_stack([t**l for l in range(power+2)]+[Y])
    x=la.lstsq(D,t*Y)[0]
    fit=(D[:,:-1]@x[:-1])/(t-x[-1])
    return x[-1]*s,rel(fit,Y)
def weak_Q(a,b,c):
    f=.5*np.hypot(1/a,1/c)
    mag=a**-2+c**-2
    return 2*np.pi*f*rwg.ETA*(a*b*c/4)*mag/(engine.RS*(b*c/a**2+a*b/c**2+a*c*mag/2))
def measure(n,delta):
    t0=now()
    mesh,_,_,dims=spherebox(delta,n)
    # TE101 has E along y, TE011 has E along x.
    a,b,c=dims
    f=np.array([.5*np.hypot(1/a,1/c),.5*np.hypot(1/b,1/c)])
    Q=[weak_Q(a,b,c),weak_Q(b,a,c)]
    slope=np.array([-a**-2/(a**-2+c**-2),b**-2/(b**-2+c**-2)])
    t=np.array([-.006,-.002,-.0006,0.,.0006,.002,.006])
    kgrid=f[:,None]*(1+t)
    grams={}
    M=engine.RS*rwg.mass(mesh)
    for fn in np.unique(kgrid):
        k=2*np.pi*fn
        z=rwg.impedance(mesh,k)+M
        e=rwg.field(mesh,k,np.zeros((1,3)))[0,[1,0]]
        grams[fn]=e@la.solve(z,e.T)
    response=np.array([[grams[z] for z in fg] for fg in kgrid])
    rows=[]
    for ix,label in enumerate(['TE101','TE011']):
        Y=response[ix,:,ix,ix]
        d,res=pole_fit(t,Y,1)
        alt,extra=pole_fit(t,Y,2)
        err=la.norm(response[ix,:,ix,1-ix])/la.norm(Y)
        rows.append(dict(n=n,M=len(mesh.edges),deformation=delta,polarization=label,
            analytic_GHz=3*f[ix],fit_GHz=3*f[ix]*(1+d.real),imag_MHz=3000*f[ix]*d.imag,
            analytic_Q=Q[ix],Q=(1+d.real)/(2*d.imag),relative_shift=d.real,
            cross_ratio=err,fit_res=res,curvature_fit=extra,fit_shift_MHz=3000*f[ix]*abs(d-alt),
            log_slope=slope[ix]))
    name=f'bare_n{n}_d{int(np.round(1000*delta)):+03d}'
    np.savez_compressed(DATA/(name+'.npz'),dims=dims,relative=t,freqGHz=3*kgrid,reaction=response)
    runtime=dict(n=n,deformation=delta,frequencies=len(grams),**cost(t0))
    return rows,runtime
def main():
    kernel_ready()
    rows=[];costs=[]
    for n,ds in [(4,[0,.03]),(6,[-.03,-.015,0,.015,.03]),(8,[0,.03])]:
        for delta in ds:
            r,t=measure(n,delta)
            print(n,delta,[(u['fit_GHz'],u['Q'],u['fit_res'],u['cross_ratio']) for u in r],t,flush=True)
            rows.extend(r); costs.append(t)
            table('bare.csv',rows)
            table('bare_cost.csv',costs)
if __name__=='__main__':main()
