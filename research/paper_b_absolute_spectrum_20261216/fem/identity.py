"""Reciprocity identities for the patch, feed and conductor comparisons."""
from full import *
RESULT=Path(os.getenv('FEM_RESULTS',OUT))

class Static(fe.System):
    def assemble(self,f,x):
        D=super().assemble(f,x)
        return D-1j*sp.block_diag([sp.csc_matrix((self.nd,self.nd)),self.X],format='csc')

def patch_pair(n,f):
    tic=start();l='2'
    a=Static(n,'L'+l)
    k=K[TONES.index(f)]
    b=load(correction_path(n,'D2'))
    S=Strip(a);C18=S.exact(18)['electrostatic'];C26=b['electrostatic']
    idx=TONES.index(f);rep=lambda x:np.broadcast_to(x,(12,*x.shape))
    X0=b['static'][idx]-rep((C18-C26)*ETA/k)
    a.X=matrix(X0)
    z,E,Jc,info=a.solve(f,np.zeros(512))
    src=outpath(n,'D2',f,'empty')
    q=load(src);Jd=q['current']
    ref=load(fe.path(n,'C2',f,'empty'))
    delta=q['z']-z
    scale=(2 if a.half else 1)*1j
    pieces=dict(vector=rep(b['magnetic'][idx]*ETA*k),
                charge=rep((C26-b['charge'][idx])*ETA/k),
                discrete=-b['discrete'][idx]-b['static'][idx]-rep(C26*ETA/k),
                quadrature=rep((C18-C26)*ETA/k))
    react=b['dynamic'][idx]-X0
    assert rel(sum(pieces.values()),react)<1.e-11
    components={key:scale*Jc.T@(matrix(M)@Jd) for key,M in pieces.items()}
    calc=sum(components.values())
    check=rel(calc,delta)
    assert check<1.e-7
    row=dict(arm=n,frequency_mhz=f,background='empty',static_check=rel(z,ref['z']),difference_check=check,
             block_relative=rel(b['dynamic'][idx],X0),port_relative=norm(delta)/norm(z),
             z0_im=z[0,0].imag,z1_im=q['z'][0,0].imag,change_im=delta[0,0].imag,change_norm=norm(delta))
    for key,val in components.items():
        row[key+'_im']=val[0,0].imag
        row[key+'_norm']=norm(val)
    row.update(timer(tic))
    save(RESULT/'identities'/f'{n}_reaction.npz',z0=z,current0=Jc,change=delta,**components,meta=json.dumps(row))
    print(row,flush=True)
    return row

def paired(n,l):
    total=start();a=setup(n,l);rows=[]
    ΔB=feedmap(a.local['wide'])-a.B
    alpha=2 if a.half else 1
    ids=a.wall
    for f in TONES:
        k=K[TONES.index(f)]
        boundary=a.K[ids,:]/(1j*k*ETA)+a.G[ids,:]+(1j*k/ETA)*a.M[ids,:]
        assert not np.any(a.T[ids,:].data) and not np.intersect1d(a.support,ids).size
        for bg in BACKGROUNDS:
            tic=start()
            D,F,W=[load(outpath(n,tag+l,f,bg)) for tag in 'DFW']
            Ed,Ew=[load(OUT/'fields'/outpath(n,tag+l,f,bg).name)['E'] for tag in 'DW']
            assert not np.any(Ew[ids])
            left=-F['current'].T@ΔB@D['z']
            right=-F['z']@ΔB.T@D['current']
            reaction=boundary@Ew
            wall=alpha*Ed[ids].T@reaction
            Δfeed=F['z']-D['z'];Δwall=W['z']-D['z']
            e1=rel(left+right,Δfeed);e2=rel(wall,Δwall)
            row=dict(arm=n,grid=l,frequency_mhz=f,background=bg,feed_error=e1,wall_error=e2,
                  feed_norm=norm(Δfeed),wall_norm=norm(Δwall),feed_relative=norm(Δfeed)/norm(D['z']),
                  wall_relative=norm(Δwall)/norm(D['z']),wall_real_relative=norm(Δwall.real)/norm(D['z'].real),
                  wall_imag_relative=norm(Δwall.imag)/norm(D['z'].imag),
                  feed_real_relative=norm(Δfeed.real)/norm(D['z'].real),
                  feed_imag_relative=norm(Δfeed.imag)/norm(D['z'].imag),**timer(tic))
            assert e1<1.e-6 and e2<1.e-5,row
            save(RESULT/'identities'/f'{n}_{l}_{f}_{bg}.npz',left=left,right=right,wall=wall,meta=json.dumps(row))
            rows.append(row)
    print(n,l,'feed',max(x['feed_error'] for x in rows),'wall',max(x['wall_error'] for x in rows),timer(total),flush=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path,default=HERE)
    args=p.parse_args();args.dest.mkdir(exist_ok=True,parents=True)
    main=[patch_pair(n,f) for n,f in [('S1',3000),('S2',3500)]]
    sheet(args.dest/'patch_trace.csv',main)
    main=[]
    for n,l in itertools.product(('S1','S2'),LEVELS):
        main.extend(paired(n,l));gc.collect()
    sheet(args.dest/'feed_wall.csv',main)
