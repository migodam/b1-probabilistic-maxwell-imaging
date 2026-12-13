"""P1 on the RWG chamber, integer state enumeration, gauges and finite counterexamples."""
from common import *
def basis_codes(pair):
    cc=np.full((37,8),pair[0],int)
    for j,ids in enumerate([*itertools.combinations(range(8),1),*itertools.combinations(range(8),2)],1):
        cc[j,list(ids)]=pair[1]
    return cc
def gauge(z,pair):
    # (Z e_i + l_{iA} e_i)^T I=0 if terminal i is in state A
    l=loads(np.tile(np.array(pair)[:,None],(1,8)))[0][:,B]
    v,w=[z[:,B]+np.eye(12)[:,B]*ll for ll in l]
    h=.5*(v[e]*w[f]+w[e]*v[f])
    return h/la.norm(h,axis=0)
def lift(k,h):
    # Orthogonal minimal real material pullbacks of the eight complex gauge directions.
    H=np.block([[h.real,-h.imag],[h.imag,h.real]])
    l,s,r=ss(k)
    assert len(s)==156 and r.shape[1]==156
    pre=r@((l.T@H)/s[:,None])
    V=la.qr(pre,mode='economic')[0]
    U=r@la.null_space(V.T@r)
    return V,U,la.norm(k@pre-H)/la.norm(H),r
def gains(z,dk):
    # Evaluate every image of the 16-dimensional block, never assemble 65610 x 512.
    ds=[]
    images=[]
    for c in np.array_split(ALL,24):
        w,i=scan(z,c)
        images.append(op(i)@dk)
    J=np.concatenate(images)
    D=np.concatenate((J.real,J.imag),axis=1)
    vals=peak(D)
    return vals,int(np.argmax(vals)),J
def compare(z,z2,codes):
    return scan(z2,codes)[0]-scan(z,codes)[0]
def finite(model,x,z,dir,U,pair):
    g=basis_codes(pair)
    gg=binary(pair)
    sign=np.sign(dir[np.argmax(abs(dir))])
    v=dir*sign
    z0=scan(z,g)[0]
    zall=scan(z,gg)[0]
    history=[]
    # Correct only in the orthogonal complement of the increment and the full-network kernel.
    for j in range(30):
        t=.1*2.**(-j)
        y=x+t*v
        err=1e10
        for it in range(12):
            if y.min()<.05 or y.max()>2:break
            zz,E=d.material(model,y)
            w,i=scan(zz,g)
            r=real((w-z0).ravel())
            dv=la.norm(r)
            history.append([j,it,t,dv,la.norm(y-x),la.norm(y-x-t*v)])
            if dv<2.9e-12:
                gap=scan(zz,gg)[0]-zall
                if la.norm(gap)<1e-11 and la.norm(y-x-t*v)<.25*t:
                    return y,v,gap,zz,t,np.array(history)
            if err<=dv*1.00001:break
            err=dv
            J=d.jac(E,i,model[-1])@U
            delta=la.lstsq(real(J),-r,cond=1e-12,check_finite=False)[0]
            if la.norm(delta)>.5*t:break
            y+=U@delta
    raise RuntimeError('No successful binary correction')
def witness_summary(x,y,z,zz,case,hwname):
    gap=compare(z,zz,ALL)
    delta=la.norm(gap,axis=1)/SIG
    best=int(np.argmax(delta))
    p=ndtr(np.sqrt(K)*delta[best]/2)
    return dict(case=case,design=hwname,distance=la.norm(y-x),relative=la.norm(y-x)/la.norm(x),
                dz=la.norm(zz-z),max_code=code(best),max_D=delta[best],sigma=SIG,N=K,best_prob=p,
                lower_error=ndtr(-np.sqrt(K)*delta[best]/2),minimax_radius=la.norm(y-x)/2),gap
def p1():
    start=d.clock()
    m=model('S1',3.)
    x=np.full(P,.45)
    z,E=d.material(m,x)
    Dz=2*d.jac(E,np.eye(12)[None],m[-1])
    k=real(Dz)
    l,s,r=ss(k)
    q=.1*np.sqrt(P)/SIG
    assert len(s)==156
    print('anchor',len(s),s[0],s[-1],r.shape)
    t=1e-5
    v=np.random.default_rng(261213071).normal(size=P)
    zp=d.material(m,x+t*v)[0]
    zm=d.material(m,x-t*v)[0]
    fd=d.rel((zp-zm)[e,f]/(2*t),Dz@v)
    sw,ii=scan(z,d.CODES)
    Ng=op(ii).reshape(-1,78)
    K3=Ng@Dz
    jacrel=d.rel(K3,d.jac(E,ii,m[-1]))
    wavefd=d.rel(compare(zm,zp,d.CODES).ravel()/(2*t),K3@v)
    print('derivative tests',fd,jacrel,wavefd,flush=True)
    hvals=la.svdvals(Ng)
    n3=(hvals>hvals[0]*THR).sum()
    u3,s3,U3=ss(real(K3))
    odd=K3.reshape(-1,8,8,8)[:,:,:,:4]-K3.reshape(-1,8,8,8)[:,:,:,::-1][:,:,:,:4]
    odd_s=la.svdvals(real(odd.reshape(-1,256)/np.sqrt(2)))*q
    kodd=k.reshape(-1,8,8,8)[:,:,:,:4]-k.reshape(-1,8,8,8)[:,:,:,::-1][:,:,:,:4]
    keven=k.reshape(-1,8,8,8)[:,:,:,:4]+k.reshape(-1,8,8,8)[:,:,:,::-1][:,:,:,:4]
    even_sv=la.svdvals(keven.reshape(-1,256)/np.sqrt(2))
    rec=dict(grid='8^3',contrast=.45,metal='main',sigma=SIG,threshold=THR,
       rkZ=r.shape[1],condZ=s[0]/s[-1],rkN_20=n3,rkK_20=U3.shape[1],sminK_20=s3[155],
       num_above_20=int(sum(s3*q>=1)),max_odd_20=odd_s[0],nodd_20=int(sum(odd_s>=1)),
       odd_norm_ratio=la.norm(kodd)/la.norm(keven),smin_even=even_sv[-1],
       fdZ=fd,chain_relative=jacrel,fdW=wavefd)
    if jacrel>1e-9 or max(fd,wavefd)>1e-5:raise RuntimeError(rec)
    d.dump(OUT/'anchor.json',rec)
    print('anchor results',rec,flush=True)
    rows=[]
    wit=[]
    arr={'x':x,'z':z,'Dz':Dz,'k_s':s,'k3_s':s3,'n3_s':hvals,'sodd':odd_s,'codes20':d.CODES,'all3':ALL}
    for pair in itertools.combinations(range(3),2):
        key=''.join(str(p) for p in pair)
        w,i=scan(z,binary(pair))
        N2=op(i).reshape(-1,78)
        ns=la.svdvals(N2)
        rankN=int(sum(ns>ns[0]*THR))
        h=gauge(z,pair)
        V,U,err,R=lift(k,h)
        # Compact material SVD via a proved network factorization and orthogonal row basis.
        K2s=real(N2@(Dz@R))
        _,s2,Q=ss(K2s)
        residual=N2@h
        k2v=N2@(Dz@V)
        direct=real(K3@V)
        u,sv,v=la.svd(direct,full_matrices=False)
        proj=la.qr(real(K3@U),mode='economic')[0]
        con=la.svdvals(direct-proj@(proj.T@direct))
        vals,ibest,J=gains(z,Dz@V)
        upper=q*np.sqrt(K)*vals
        rows.append(dict(pair=key,rankN=rankN,rankK=Q.shape[1],null=P-Q.shape[1],
             gauge_rank=np.linalg.matrix_rank(h),gauge_resid=la.norm(residual)/la.norm(N2)/la.norm(h),
             min_lift_resid=err,max_2_leak=q*la.norm(k2v),sminN=ns[69],snextN=ns[70],
             sminK=s2[139],snextK=s2[140],single_K20=sv[0]*q,direct_over=int(sum(sv*q>=1)),
             cond_K20=con[0]*q,cond_over=int(sum(con*q>=1)),best_code=code(ibest),
             max_K20=upper[ibest],min_K20=upper.min()))
        print(key,rows[-1],flush=True)
        arr.update({key+'_'+name:val for name,val in
                    dict(H=h,V=V,svN=ns,sv2=s2,prof=sv*q,cond=con*q,peak=upper).items()})
        if pair==(0,2):
            y,vec,gap,zz,t,hist=finite(m,x,z,V@v[0],U,pair)
            summ,gap3=witness_summary(x,y,z,zz,'binary','S1')
            wit.append(summ)
            arr.update(y=y,dir=vec,gap2=gap,gap3=gap3,zz=zz,t=t,history=hist)
            print('finite',summ,'gap',la.norm(gap),flush=True)
    xx=sectors()[0]
    yy=sectors()[1]
    zb=d.material(m,xx)[0]
    zc=d.material(m,yy)[0]
    summ,gapm=witness_summary(xx,yy,zb,zc,'mirror','S1')
    wit.append(summ)
    arr.update(mirror_x=xx,mirror_y=yy,mirror_z=zb,mirror_zz=zc,mirror_gap3=gapm)
    print('mirror',summ,flush=True)
    np.savez_compressed(OUT/'increment.npz',**arr)
    outcsv('increment',rows)
    outcsv('pairs_S1',wit)
    write_cost(start,'increment')
def cross():
    start=d.clock()
    m=model('S2',3.)
    old=np.load(OUT/'increment.npz')
    rows=[]
    for tag,prefix in [('binary',''),('mirror','mirror_')]:
        x,y=old[prefix+'x'],old[prefix+'y']
        zx=d.material(m,x)[0]
        zy=d.material(m,y)[0]
        row,gap=witness_summary(x,y,zx,zy,tag,'S2')
        rows.append(row)
        print(row)
        np.savez_compressed(OUT/('cross_'+tag+'.npz'),z=zx,zz=zy,gap3=gap)
    outcsv('pairs_S2',rows)
    write_cost(start,'cross')
if __name__=='__main__':
    if len(sys.argv)==1 or 'S1' in sys.argv: p1()
    if len(sys.argv)==1 or 'S2' in sys.argv: cross()
