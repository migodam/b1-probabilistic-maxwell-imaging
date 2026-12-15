"""Inspect tetrahedral air around the fixed strips and replay the fields at open-circuit currents."""
from em_tangent import *
from em_enrich import Enriched,bubbles
from em_volume import mass16,matrix
import argparse, itertools,gc
ALL=('L1','L2','L3','L2p','L4','L2r')

def system(arm,lvl):
    return Enriched(arm,lvl) if lvl in ('L2p','L4','L2r') else System(arm,lvl)

def bands(a):
    c=a.nodal[a.tet].mean(axis=1)
    df=np.full(len(c),np.inf);ds=np.full(len(c),np.inf)
    for p,v,w in zip(a.m['ctr'],a.m['v'],a.m['w']):
        d=c-p
        d-=np.clip(d@w,-.012,.012)[:,None]*w
        df=np.minimum(df,norm(d,axis=1))
        d-=np.clip(d@v,-.15,.15)[:,None]*v
        ds=np.minimum(ds,norm(d,axis=1))
    group=np.where(df<=.024,0,np.where(ds<=.024,1,2))
    group[a.first:]=3
    return group

def mesh_info(a):
    """Distances from actual trace triangles and current-carrying perimeters to volume vertices."""
    m=a.m;x=a.nodal;n=len(x)
    def ids(cells):
        raw=np.sort(cells,axis=-1).reshape(-1,cells.shape[-1]).astype(np.int64)
        idx=raw[:,0]
        for v in raw[:,1:].T:idx=idx*n+v
        return idx
    tri=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    fid=ids(a.tet[:,tri]);ip=np.argsort(fid);fid=fid[ip]
    k,l=np.triu_indices(4,1)
    links=a.tet[:,np.stack([k,l],axis=1)];pair=ids(links)
    jp=np.argsort(pair);pair=pair[jp]
    h=[];normalfeed=[];side=[];tips=[];width=[]
    for r,foil in enumerate(m['foil']):
        center=m['ctr'][r];v=m['v'][r];w=m['w'][r];normal=np.cross(v,w)
        key=ids(foil);lower=np.searchsorted(fid,key)
        assert np.all(np.searchsorted(fid,key,side='right')==lower+2)
        other=a.tet.ravel()[ip[np.stack([lower,lower+1],axis=1)]]
        d=abs((x[other]-center)@normal)
        h.extend(d.ravel())
        isfeed=np.any(abs((x[foil]-center)@v)<1.e-8,axis=1)
        normalfeed.extend(d[isfeed].ravel())
        i,j=np.triu_indices(3,1)
        perimeter,count=np.unique(ids(foil[:,np.stack([i,j],axis=1)]),return_counts=True)
        perimeter=perimeter[count==1]
        for edge in perimeter:
            aa,bb=x[edge//n],x[edge%n]
            start,end=np.searchsorted(pair,edge),np.searchsorted(pair,edge,side='right')
            incident=a.tet[jp[start:end]//6]
            selected=np.unique(incident)
            outsiders=selected[~np.isin(selected,foil)]
            if not len(outsiders):continue
            d=x[outsiders]-aa
            t=np.clip(d@(bb-aa)/norm(bb-aa)**2,0.,1.)
            minimum=norm(d-t[:,None]*(bb-aa),axis=1).min()
            if abs((aa-bb)@v)>.5*norm(aa-bb):side.append(minimum)
            elif abs((aa-center)@v)>.1:tips.append(minimum)
    xp=x[links]
    quality=12*(3*a.vol)**(2./3.)/np.sum((xp[:,:,1,:]-xp[:,:,0,:])**2,axis=(1,2))
    q=json.loads(str(m['meta']))
    row=dict(arm=a.arm,level=a.level,ntet=len(a.tet),nodes=n,field_dof=a.nd,trace_current_dof=a.nstrip,
             ng=a.nd-getattr(a,'nd0',a.nd),edge_quality_min=quality.min(),median_quality=np.median(quality),
             rod_length_cells=int(m['ns']),width_cells=int(m['nw']),air_parameter=LEVELS['L2' if a.level=='L2r' else q['level']][0],
             axial_trace_step=.30/((3 if a.level=='L2r' else 2)*int(m['ns'])),corrected_slivers=len(q.get('repairs',[])),
             min_volume=np.min(a.vol),roi_volume_error=q['max_cell_volume_err'],
             shared_mesh_s=q['elapsed_s'],shared_mesh_cpu_s=q['cpu_s'])
    for name,samples in [('normal',h),('feed_normal',normalfeed),('side_neighbor',side),('tip_neighbor',tips)]:
        for label,value in zip(('p05','median','p95'),np.percentile(samples,[5,50,95])):
            row[name+'_'+label]=value
    return row

def analytic_modes(a):
    """Unloaded rectangular PEC mode interpolation diagnostic using the S1 volume mesh only."""
    if a.arm!='S1':return []
    n=len(a.nodal)
    starts=a.nodal[a.edges//n]+.5*SIZE
    step=a.nodal[a.edges%n]-a.nodal[a.edges//n]
    nodes,weights=np.polynomial.legendre.leggauss(12)
    cases=[]
    for m,p in ((1,1),(2,1),(1,2)):
        k=np.pi*([m,p]/SIZE[:2])
        exact_ghz=3*norm(k)/(2*np.pi)
        e=np.zeros(a.nd)
        for t,w in zip(nodes,weights):
            angle=(starts[:,:2]+(t+1)*.5*step[:,:2])*k
            e[:len(step)]+=.5*w*np.sin(angle[:,0])*np.sin(angle[:,1])*step[:,2]
        total=e@(a.M@e)
        rayleigh=e@(a.K@e)/total
        f_ghz=3*np.sqrt(rayleigh)/(2*np.pi)
        cases.append(dict(level=a.level,arm=a.arm,mode=f'Ez_{m}{p}0',
                          analytic_ghz=exact_ghz,whitney_rayleigh_ghz=f_ghz,
                          freq_relative=f_ghz/exact_ghz-1,mass_relative=total/(np.prod(SIZE)/8)-1))
    return cases

def per_port(a,regions,f,bg,Z,E,j,extra16=None):
    k=2*np.pi*f/3000.
    fac=2 if a.half else 1
    mass=np.zeros((len(a.tet),12));curl=np.zeros_like(mass)
    for startidx in range(0,len(a.tet),2048):
        cut=slice(startidx,startidx+2048)
        X=scatter_vertex(E,a.ix[cut])
        B=a.curl[cut].swapaxes(1,2)@X
        curl[cut]=np.sum(abs(B)**2,axis=1)*a.vol[cut,None]/(k*ETA)
        F=whitney(a.grad[cut]).swapaxes(2,3)@X[:,None,:,:]
        if hasattr(a,'ig'):
            G=scatter_vertex(E,a.ig[cut])
            F+=bubbles(a.grad[cut]).swapaxes(2,3)@G[:,None,:,:]
        value=np.sum(abs(F)**2,axis=(1,2))+np.sum(abs(np.sum(F,axis=1))**2,axis=1)
        mass[cut]=value*a.vol[cut,None]/20.
    if bg=='sphere':mass[a.first:]*=(1+sphere()[a.cell])[:,None]
    if bg=='sphere16':
        v=scatter_vertex(E,a.ix[a.first:])
        mass[a.first:]+=np.sum((extra16@v)*v.conj(),axis=1).real
    mass*=k/ETA
    wall=fac*np.diag(E.conj().T@(a.G@E)).real
    strip=fac*np.diag(j.conj().T@(a.R@j)).real
    Z11=wall+strip+1j*fac*(curl.sum(axis=0)-mass.sum(axis=0))
    proof=rel(Z11,np.diag(Z))
    assert proof<1.e-7,proof
    rows=[]
    for port in range(12):
        info=dict(arm=a.arm,level=a.level,frequency_mhz=f,background=bg,port=port,
                  resistance=Z[port,port].real,reactance=Z[port,port].imag,wall_R=wall[port],strip_R=strip[port],
                  direct_relative=proof)
        for order,tag in enumerate(('feed','strip','air','roi')):
            B=fac*curl[regions==order,port].sum()
            M=fac*mass[regions==order,port].sum()
            info.update({tag+'_magnetic':B,tag+'_electric':M,tag+'_X':B-M})
        rows.append(info)
    return rows

def audit(arms,levels,frequencies,output):
    device=[];records=[];powers=[];modes=[]
    for lvl,arm in itertools.product(levels,arms):
        ti=start();a=system(arm,lvl)
        summary=mesh_info(a);modes.extend(analytic_modes(a))
        regions=bands(a)
        bglist=['empty','sphere','sphere16']
        delta16,_=mass16(a)
        for f in frequencies:
            for bg in bglist:
                src=path(arm,lvl,f,bg)
                b=load(src);Y=load(RUN/'fields'/src.name)
                E,j=Y['E'],Y['j'];z=b['z']
                row=json.loads(str(b['meta']))
                powers.extend(per_port(a,regions,f,bg,z,E,j,delta16))
                k=2*np.pi*f/3000;q=1j*k/ETA
                mf=a.M@E
                if bg=='sphere':mf+=matrix(a,a.localM[a.first:]*sphere()[a.cell,None,None])@E
                if bg=='sphere16':mf+=matrix(a,delta16)@E
                wall=a.G@E
                current=a.T@j
                amp=2 if a.half else 1
                cg=a.K@E/(1j*k*ETA)
                row.update(field_balance=rel(cg+q*mf+wall,current),
                   flux_balance=rel(a.T.T@E+a.R@j,a.B@z/amp),
                   feed_readout=rel(a.B.T@j,np.eye(12)),
                   file=src.name,fields='fields/'+src.name)
                assert max(row[k] for k in ('field_balance','flux_balance','feed_readout'))<1.e-7
                records.append(row)
        summary.update({'audit_'+key:value for key,value in timer(ti).items()})
        print('verified',arm,lvl,timer(ti),flush=True)
        device.append(summary)
        del a
        gc.collect()
    for dest,rows in [('mesh.csv',device),('ports.csv',powers),('matrix_metrics.csv',records),
                      ('analytic_modes.csv',modes)]:
        if len(rows):sheet(output/dest,rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',nargs='+',default=['S1','S2'])
    p.add_argument('--tone',nargs='+',type=int,default=TONES)
    p.add_argument('--level',nargs='+',default=ALL)
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    audit(args.arm,args.level,args.tone,args.out)
