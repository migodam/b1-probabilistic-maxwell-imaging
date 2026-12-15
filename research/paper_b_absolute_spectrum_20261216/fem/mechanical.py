"""Shape differentiation of an individual strip's moving local vacuum patch at fixed topology."""
from full import *
from types import SimpleNamespace
from copy import copy
from itertools import product

def velocity(a):return [et.strip_motion(a,r) for r in range(12)]

def rigid(m,r,q,h):
    center,V,W=m['ctr'][r],m['v'][r],m['w'][r]
    if q<3:return center+h*m['move'][r,q],V,W
    b=np.deg2rad(h)
    return center,V*np.cos(b)+W*np.sin(b),W*np.cos(b)-V*np.sin(b)

def boundary_derivative(a,strip,s,r,other,q,movement,h):
    node=movement[s['nodes']]
    if r!=other and not np.any(node):return None
    out=[]
    for shift in [h,-h]:
        holder=SimpleNamespace(m=a.m,half=a.half)
        if r==other:
            c,u,w=rigid(a.m,r,q,shift)
            m={key:a.m[key].copy() for key in ('ctr','v','w')}
            m['ctr'][r]=c;m['v'][r]=u;m['w'][r]=w
            holder.m=m
        data=dict(coords=s['coords']+shift*node,ids=s['ids'])
        D,W,_=boundary(strip,data,holder,r)
        out.append(D+K[:,None,None]**2*W)
    return (out[0]-out[1])/(2*h)

def element_range(a,s):
    ii=s['ii'];bb=s['bb']
    local=np.full(a.nd+1,-1,np.int32)
    local[ii]=np.arange(len(ii));local[bb]=np.arange(len(bb))+len(ii)
    ix=local[a.ix]
    which=np.flatnonzero(np.any((ix>=0)&(ix<len(ii)),axis=1))
    return which,ix[which],a.tet[which]

def variation(a,movement,area,ni,nb):
    which,ix,vertices=area
    take=np.flatnonzero(np.any(movement[vertices]!=0.,axis=(1,2)))
    if not len(take):return None
    el=which[take];g=a.grad[el]
    A=movement[vertices[take]].transpose(0,2,1)@g
    L=A+A.transpose(0,2,1)-np.trace(A,axis1=1,axis2=2)[:,None,None]*np.eye(3)
    V=a.vol[el,None,None];N=fe.whitney(g);C=a.curl[el]
    Kp=C@(L@C.swapaxes(1,2))*V
    Nm=N@L[:,None]
    Mp=fe.local_mass(N,Nm,a.vol[el])
    col=ix[take];row=np.where(col<ni,col,-1)
    def assemble(M):
        D=fe.scatter(M,row,col,ni,ni+nb)
        D.eliminate_zeros()
        return D.tocsr()
    # For K-k^2 M, the derivative of the covariant mass form has opposite sign.
    return assemble(Kp),assemble(Mp)

def unit_sensitivities(a,strip,s,r,js):
    D,W,_=boundary(strip,s,a,r)
    T=s['T'];stored=[]
    sl=slice(r*strip.na,(r+1)*strip.na)
    defects=[]
    for idx,k in enumerate(K):
        J=np.column_stack(js[idx])[sl]
        U=(D[idx]+k*k*W[idx])@J
        A=s['Ki']-k*k*s['Mi']
        C=s['Kb']-k*k*s['Mb']
        lu=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=.01)
        t=T@J
        inputs=np.column_stack([t,k*k*t-C@U])
        solutions=lu.solve(inputs.real)+1j*lu.solve(inputs.imag)
        Z,Y=np.split(solutions,2,axis=1)
        defect=rel(A@solutions,inputs)
        raw=(T.T@Y)*ETA/k
        cross=sym(J.T@raw)
        test=J.T@a.local['discrete'][idx,r]@J
        consistency=rel(cross,test)
        assert max(defect,consistency)<1.e-7,(r,idx,defect,consistency)
        defects.append(dict(residual=defect,consistency=consistency))
        stored.append((J,Z.T,np.vstack([Y,U]),(C.T@Z).T))
        del lu
    return stored,defects

def compute(n,l,step=2.e-5,branch='D'):
    total=start()
    a=setup(n,l,branch=branch);strip=Strip(a);vel=velocity(a)
    shape=(4,2,48,12,12)
    bulk=np.zeros(shape,complex);own=np.zeros_like(bulk);adjacent=np.zeros_like(bulk)
    js=[];title=branch+l;rows=[];times=np.zeros((4,2,2))
    for i,f in enumerate(TONES):
        pair=[]
        for j,bg in enumerate(('empty','sphere')):
            tic=start()
            path=outpath(n,title,f,bg)
            pair.append(load(path)['current'])
            E=load(OUT/'fields'/path.name)['E']
            bulk[i,j]=et.motion(a,f,E)
            del E
            tm=timer(tic);times[i,j]=tm['elapsed_s'],tm['cpu_s']
        js.append(pair)
    patch=start()
    print('base',n,l,timer(total),flush=True)
    for r in range(12):
        tic=start();s,_=support(a,.041,r,strip)
        area=element_range(a,s)
        nb=len(s['bb']);ni=len(s['ii'])
        local,check=unit_sensitivities(a,strip,s,r,js)
        coupled=[];ntr=0
        for other in range(12):
            if not np.any(vel[other][np.unique(area[2])]) and other!=r:continue
            coupled.append(other)
            for direction in range(2 if a.half else 4):
                v=vel[other][:,direction]
                blocks=variation(a,v,area,ni,nb)
                dU=boundary_derivative(a,strip,s,r,other,direction,v,step)
                if dU is not None:ntr+=1
                if blocks is None and dU is None:continue
                for idx,k in enumerate(K):
                    J,Zt,expanded,Zbt=local[idx]
                    value=np.zeros((24,24),complex)
                    if blocks is not None:
                        kp,mp=blocks
                        value+=Zt@(kp@expanded+k*k*(mp@expanded))
                    if dU is not None:value+=Zbt@(dU[idx]@J)
                    value=1j*(2 if a.half else 1)*ETA/k*sym(value)
                    dest=own if r==other else adjacent
                    dest[idx,0,4*other+direction]+=value[:12,:12]
                    dest[idx,1,4*other+direction]+=value[12:,12:]
        row=dict(arm=n,level=title,strip=r,affected_source_count=len(coupled),
              affected_sources=','.join(map(str,coupled)),trace_derivative_count=ntr,
              local_residual=max(v['residual'] for v in check),
              field_roundtrip=max(v['consistency'] for v in check),**timer(tic))
        rows.append(row)
        print(n,title,r,'coupled',coupled,'sec',round(row['elapsed_s'],2),'MiB',round(row['peak_mib']),flush=True)
        del local,s
    pt=timer(patch)
    dg=bulk+own+adjacent
    production=timer(total)
    for i,f in enumerate(TONES):
        for j,bg in enumerate(('empty','sphere')):
            file=OUT/'dg'/outpath(n,title,f,bg).name
            x=dg[i,j]
            symmetry=rel(x,x.transpose(0,2,1));assert symmetry<1.e-7
            if a.half:assert np.max(abs(x.reshape(12,4,12,12)[:,2:]))==0.
            meta=dict(arm=n,level=title,frequency_mhz=f,background=bg,step=step,symmetry=symmetry,
                  bulk_norm=norm(bulk[i,j]),own_norm=norm(own[i,j]),neighbor_norm=norm(adjacent[i,j]),
                  combined_norm=norm(x),bulk_s=times[i,j,0],bulk_cpu_s=times[i,j,1],
                  local_s=pt['elapsed_s'],local_cpu_s=pt['cpu_s'],**production)
            save(file,dg=x,bulk=bulk[i,j],own=own[i,j],neighbor=adjacent[i,j],meta=json.dumps(meta))
    (OUT/'dg'/f'{n}_{title}.json').write_text(json.dumps(rows,indent=2))
    print('done',n,title,production,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--layouts',nargs='+',default=['S1','S2'])
    parser.add_argument('--grids',nargs='+',default=['2r','5'])
    args=parser.parse_args()
    for grid,n in product(args.grids,args.layouts):
        compute(n,grid)
        gc.collect()
