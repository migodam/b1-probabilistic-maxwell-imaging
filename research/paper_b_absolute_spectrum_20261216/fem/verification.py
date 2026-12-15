"""Independent singular cubature, support sensitivity, and a direct differentiated solve."""
from full import *
RESULT=Path(os.getenv('FEM_RESULTS',OUT))
from scipy.spatial.distance import cdist

def coincidence(tri,k,order=32):
    # Transform the difference of two points in one triangle into six sectors.
    # Conditional on (r,t), both points have the same remaining simplex variable.
    z,q=gauss(order)
    X,Y=np.meshgrid(z,z)
    radius=X.ravel();angle=Y.ravel()
    w=np.outer(q,q).ravel()
    area=abs(np.linalg.det(tri[1:]-tri[:1]))*.5
    center=tri.mean(axis=0)
    var=np.sum((tri-center)**2)/12.
    value=np.zeros(10)
    for i in range(3):
        a=tri[i];b=tri[(i+1)%3];c=tri[(i+2)%3]
        other=angle[:,None]*b+(1-angle[:,None])*c
        pair=(1-radius[:,None])*center
        plus=radius[:,None]*a+pair;minus=radius[:,None]*other+pair
        r=radius*norm(other-a,axis=1)
        coeff=2*area**2*w*radius*(1-radius)**2*np.cos(k*r)/r
        value[0]+=2*coeff.sum()
        dot=(plus[:,None]-tri)@(minus[:,None]-tri).transpose(0,2,1)
        dot+=((1-radius)**2*var)[:,None,None]
        moment=np.tensordot(coeff,dot,axes=1)
        value[1:]+=(moment+moment.T).ravel()
    return value

def separated(t,u,k,order=12):
    points,w=triangle(order)
    left=points@t;right=points@u
    area=abs(np.linalg.det(t[1:]-t[:1]))*.5
    R=cdist(left,right)
    G=area**2*np.outer(w,w)*np.cos(k*R)/R
    linear=np.einsum('ijk,plk,ip->jl',left[:,None]-t,right[:,None]-u,G,optimize=True)
    return np.r_[G.sum(),linear.ravel()]

def pair_checks(n,l,alt):
    a=field_space(n,l,alt);strip=Strip(a)
    T=strip.tri
    rows=[]
    for sign in ([1,-1] if a.half else [1]):
        U=T*[sign,1]
        out=np.empty((len(T),len(T),41))
        ga,w=gauss(26)
        lib().pairs(len(T),T,U,len(ga),ga,w,K,out)
        pairs=[(0,len(T)-1),(2,15),(1,20)]
        if sign==1:pairs.extend([(0,0),(1,1),(2,2)])
        for r,s in pairs:
            for i,k in enumerate(K):
                ref=coincidence(T[r],k) if r==s else separated(T[r],U[s],k)
                q=out[r,s,10*i:10*(i+1)]
                rows.append(dict(arm=n,level=alt+l,frequency_mhz=TONES[i],first=r,second=s,image=sign<0,
                          coincident=r==s,scalar=rel(q[:1],ref[:1]),vector=rel(q[1:],ref[1:])))
    return rows

def independent(n,l,f,bg,model,suffix='',preset='dynamic',material=False):
    tic=start()
    a=setup(n,l,suffix,branch="A" if model=="A" else "D")
    direct=configure(a,f,preset)
    D,X=direct
    if preset=='static':
        strip=Strip(a)
        low=strip.exact(18)['electrostatic']
        high=a.local['electrostatic']
        adj=(high-low)*ETA/K[TONES.index(f)]
        D=D-1j*sp.block_diag([sp.csc_matrix((a.nd,a.nd)),matrix([adj]*12)],format='csc')
    pec=model=='W'
    B=feedmap(a.local['wide']) if model=='F' else a.B
    rhs=np.vstack([np.zeros((a.nd,12)),-B]).astype(complex)
    q=2j*np.pi*f/3000/ETA
    if bg!='empty':D=D+q*ev.shift(a,a.patches[bg])
    keep=active(a,pec)
    # Full nested dissection, with no reserved material region.
    H=D[keep,:][:,keep].astype(bool);H.setdiag(False);H.eliminate_zeros()
    graph=H.maximum(H.T).tocsr();graph.sort_indices()
    perm,_=pymetis.nested_dissection(pymetis.CSRAdjacency(graph.indptr,graph.indices),options=pymetis.Options(seed=841))
    ix=keep[perm]
    LU=splu(D[ix,:][:,ix].tocsc(),permc_spec='NATURAL',diag_pivot_thresh=0.,options={'SymmetricMode':True})
    def inverse(v):
        y=np.zeros_like(v)
        y[ix]=LU.solve(np.asfortranarray(v[ix]))
        return y
    field=inverse(rhs)
    Z=inv(B.T@field[a.nd:]);factor=2 if a.half else 1
    z=Z*factor
    ref=load(fe.path(n,'C'+l,f,bg)) if preset=='static' else load(outpath(n,model+l,f,bg))
    row=dict(arm=n,level=model+l,frequency_mhz=f,background=bg,test=suffix or ('static18' if preset=='static' else 'full'),
             residual=rel((D@field)[ix],rhs[ix]),z_difference=rel(z,ref['z']),z11_im=z[0,0].imag)
    if suffix:
        base=load(correction_path(n,'D'+l))
        row['block_difference']=rel(a.local['dynamic'][TONES.index(f)],base['dynamic'][TONES.index(f)])
    if material:
        d=np.cos(np.arange(512)*.79+.6)*fe.sphere()
        if a.half:d=.5*(d+d.reshape(-1,8)[:,::-1].ravel())
        M=ev.matrix(a,a.localM[a.first:]*d[a.cell,None,None])
        induced=np.zeros_like(rhs);induced[:a.nd]=-q*(M@field[:a.nd])
        df=inverse(induced)
        dZ=-factor*Z@(B.T@df[a.nd:])@Z
        predicted=np.einsum('i,ijk->jk',d,ref['dz'])
        row['direct_dz']=rel(predicted,dZ)
    row.update(timer(tic))
    print(row,flush=True)
    return row,z

def local_tests(n,f):
    rows=[];payload={}
    for mode in ['_high','_r034','_r050','static','D','F','W']:
        if mode.startswith('_'):
            row,z=independent(n,'2',f,'empty','D',suffix=mode)
        elif mode=='static':
            row,z=independent(n,'2',f,'empty','C',preset='static')
        else:
            row,z=independent(n,'2',f,'sphere',mode,material=True)
        rows.append(row)
        payload[mode]=z
        gc.collect()
    save(RESULT/'local'/f'{n}_D2_checks.npz',meta=json.dumps(rows),**payload)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--one',nargs=4,metavar=('S1_OR_S2','LAYER','MHz','BACKGROUND'))
    p.add_argument('--stage',choices=['pairs','systems','all'],default='all')
    p.add_argument('--dest',type=Path,default=HERE)
    args=p.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    if args.one:
        n,layer,f,bg=args.one
        assert n in ('S1','S2') and layer[0] in 'DAFW' and bg in BACKGROUNDS and int(f) in TONES
        row,_=independent(n,layer[1:],int(f),bg,layer[0],material=bg!='sphere16')
        assert max(row['z_difference'],row.get('direct_dz',0.))<1.e-6
        raise SystemExit
    if args.stage in ['pairs','all']:
        results=[]
        for l,tag in [('2','D'),('3','D'),('2','A')]:
            for n in ('S1','S2'):
                rows=pair_checks(n,l,tag)
                print(n,tag+l,[(co,max(r['scalar'] for r in rows if r['coincident']==co),
                  max(r['vector'] for r in rows if r['coincident']==co)) for co in (False,True)],flush=True)
                results.extend(rows)
        sheet(args.dest/'pairs.csv',results)
    if args.stage in ['systems','all']:
        results=[]
        for n,f in [('S1',3000),('S2',3500)]:results.extend(local_tests(n,f))
        sheet(args.dest/'probes.csv',results)
