"""Independent deformed-mesh finite difference without changing the local edge sets."""
from mechanical import *
from copy import deepcopy

def mesh_offset(a,direction,h):
    m=deepcopy(a.m)
    dx=sum((et.strip_motion(a,r)*direction[4*r:4*r+4][None,:,None]).sum(1) for r in range(12))
    m['xyz']+=h*dx
    for r in range(12):
        c,u,w=directions(a,r)
        t=direction[4*r:4*r+4]*h
        m['ctr'][r]=c+t[:3]@a.m['move'][r]
        rad=np.deg2rad(t[3])
        m['v'][r]=u*np.cos(rad)+w*np.sin(rad)
        m['w'][r]=w*np.cos(rad)-u*np.sin(rad)
        ids=np.unique(m['foil'][r])
        uv=a.nodal[ids]-c
        m['xyz'][ids]=m['ctr'][r]+(uv@u)[:,None]*m['v'][r]+(uv@w)[:,None]*m['w'][r]
    return m

class Perturbed(fe.System):
    def assemble(self,f,x):
        D=super().assemble(f,x)
        return D-1j*sp.block_diag([sp.csc_matrix((self.nd,self.nd)),self.patch_reactance],format='csc')

def perturbed(a,t,h,f,bgs):
    k=K[TONES.index(f)]
    g=mesh_offset(a,t,h)
    b=Perturbed(a.arm,a.level,mesh=g)
    if a.branch=='A':
        from overlay import replace
        replace(b)
    strip=Strip(b);blocks=[];residual=[]
    for r in range(12):
        c,u,w=directions(a,r)
        d=a.nodal-c
        distance=norm(d-np.clip(d@u,-.15,.15)[:,None]*u-np.clip(d@w,-.012,.012)[:,None]*w,axis=1)
        s,_=support(b,.041,r,strip,fixed=distance<.041)
        D,W,_=boundary(strip,s,b,r)
        U=(D+k*k*W)[TONES.index(f)]
        A=s['Ki']-k*k*s['Mi']
        C=s['Kb']-k*k*s['Mb']
        T=s['T'];rhs=k*k*T-C@U
        lu=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=.01)
        Y=lu.solve(rhs)
        residual.append(rel(A@Y+C@U,k*k*T))
        blocks.append(a.local['continuous'][TONES.index(f)]-sym(T.T@Y)*ETA/k)
        del lu
    b.patch_reactance=matrix(blocks)
    out={}
    for bg in bgs:
        z,E,J,row=b.solve(f,fe.sphere() if bg=='sphere' else np.zeros(512))
        residual.extend((row['residual'],row['reciprocity'],row['energy_error']))
        out[bg]=z
        del E,J
    return out,max(residual)

def check(n,l,f,step=2.e-4,bgs=('empty','sphere'),branch='D'):
    tic=start();a=setup(n,l,branch=branch)
    arr=np.sin(np.arange(48)*7.31+.4)
    if n=='S1':arr.reshape(12,4)[:,2:]=0.
    values=[];errors=[]
    for h in (-step,step):
        z,e=perturbed(a,arr,h,f,bgs)
        print('offset',n,l,h,e,timer(tic),flush=True)
        values.append(z);errors.append(e)
    data=[];cost=timer(tic)
    for bg in bgs:
        dg=load(OUT/'dg'/outpath(n,branch+l,f,bg).name)
        approx=(values[1][bg]-values[0][bg])/(2*step)
        act=lambda X:np.einsum('i,ijk->jk',arr,dg[X])
        prediction=act('dg')
        row=dict(arm=n,level=branch+l,frequency_mhz=f,background=bg,step=step,
           derivative_relative=rel(prediction,approx),bulk_only=rel(act('bulk'),approx),
           omit_neighbor=rel(act('bulk')+act('own'),approx),solves_max=max(errors),**cost)
        print(row,flush=True)
        data.append(row)
    path=OUT/'dg'/f'{n}_{branch}{l}_{f}_offset.npz'
    save(path,direction=arr,step=step,**{bg:np.stack([x[bg] for x in values]) for bg in bgs},meta=json.dumps(data))
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--layouts',nargs='+',default=['S1','S2'])
    p.add_argument('--grids',nargs='+',default=['2r','5'])
    p.add_argument('--step',type=float,default=2.e-4)
    args=p.parse_args()
    for l,n in product(args.grids,args.layouts):
        check(n,l,3000 if n=='S1' else 3500,args.step)
        gc.collect()
