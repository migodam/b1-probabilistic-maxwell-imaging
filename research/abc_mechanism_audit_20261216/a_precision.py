"""Double-precision local checks of all replay discrepancies larger than 0.01 in step norm."""
from a_same import *
def main(diagnose=False):
    start=time.perf_counter();rows=[];r=read(D/'A_steps.csv')
    chosen=[x for x in r if x['proposed_step_replay_abs']!='NA' and float(x['proposed_step_replay_abs'])>.01]
    if not chosen:return
    def angle(x,y):
        return np.degrees(np.arccos(np.clip(x@y/norm(x)/norm(y),-1.,1.)))
    def solve_at(x,cores,f):
        return [(t[:16],w) for t,w,_,_ in (fld.solve(c,x,a) for c,a in zip(cores,fld.loss(f)))]
    for b in BANDS:
        c=[s for s in chosen if s['band']==b]
        if not c:continue
        f=np.load(W/'input/data/train'/(key(b,0)+'.npz'))['f'];cores=fld.build(8,300,f=f)
        blank=fld.empty(cores)[:,:16];Ti=np.stack([t for t,_ in solve_at(np.full(512,.025),cores,f)])
        for z in c:
            i=int(z['object'][1:]);j,l=divmod(i-1,3);m=z['method'];h=float(z['delta'])
            a,pre=int(z['row']),int(z['before']);n=name(b,j,m)
            x0=np.load(A/'data/fit'/(n+'.npz'))['states'][:,l];x=x0[pre]
            S=np.load(W/'input/data/train'/(key(b,j)+'.npz'))['S'][l]
            U=(S-fld.ZERO*np.eye(16))/fld.GAIN;U=(U+U.transpose(0,2,1))*.5
            T,w=map(np.stack,zip(*solve_at(x,cores,f)))
            J=np.einsum('fnki,fnkj->fnij',w.reshape(6,512,3,16),w.reshape(6,512,3,16))*fld.loss(f)[:,None,None,None]
            goal,Lu=load(U,h);pred,L=load(T,h);R=L
            E=pred-goal
            if m=='Frozen':
                L=load(Ti,h)[1];R=Lu;E=L@(T-U)@R
            scale=1/np.sqrt(6)/norm(goal-load(blank,h)[0],axis=(1,2))
            y=(E*scale[:,None,None]).ravel()
            mat=(L[:,None]@J@R[:,None]*scale[:,None,None,None]).transpose(0,2,3,1).reshape(-1,512)
            Z=np.vstack([mat.real,mat.imag]);_,gt,Q=tv(x)
            g=Z.T@np.r_[y.real,y.imag]+.5*gt;H=Z.T@Z+.5*Q
            reg=float(z['lambda_before'])*H.diagonal().mean()
            free,clip,dx,sz,kind,hit=active(H,g,x,reg)
            with np.load(W/'run'/('trace_'+n+'.npz')) as v:
                f32,p32=v['free'][a,l],v['step'][a,l]
            hs=lambda d:((x+d<0)&(g>0))|((x+d>12)&(g<0))
            d=x0[a]-x
            if diagnose:
                from a_boundary import probe
                rows.extend(probe(z,Z,Q,g,float(z['lambda_before']),x,free,d,f32))
                continue
            rows.append(dict(object=z['object'],band=b,method=m,row=a,step=norm(d),loaded_condition=np.linalg.cond(H+reg*np.eye(512)),
              active_changed=np.sum(hs(free)!=hs(f32)),mixed_rel=norm(p32-d)/norm(d),double_rel=norm(dx-d)/norm(d),
              mixed_angle_deg=angle(p32,d),double_angle_deg=angle(dx,d),free_mixed_double=norm(f32-free)/norm(free)))
    if diagnose:return rows
    save(D/'A_precision.csv',rows)
    print('flagged',len(rows),'elapsed',time.perf_counter()-start)
if __name__=='__main__':main()
