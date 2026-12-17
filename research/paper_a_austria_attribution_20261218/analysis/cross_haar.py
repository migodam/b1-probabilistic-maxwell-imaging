"""Common physical gradients of archived 20^3 states. No labels or reserved measurements."""
import os,sys,json,csv,time
from pathlib import Path
D0=Path(__file__).resolve().parent
Z0=D0.parents[1]/'.artifacts'/D0.name/'cross'
Z0.mkdir(exist_ok=True,parents=True)
os.environ.update(TONE_BASE='t4',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,str(D0.parent/'paper_a_vpd_tone_convergence_20261217'))
from wavelet import *
def idx(a,m,mode):
    z=load(L/f'{a}_{m}.npz')
    h=json.loads(str(z['meta']));rr=json.loads(str(z['rows']))
    cut={'VPD':12,'CIE_LM':12,'CIE':0,'Joint':h['aux'].get('cut',0)}[m]
    assert h['stop']=='stable' and (m!='Joint' or cut in [2,4])
    j=len(rr)-1 if mode=='last' else 12-int(cut)
    if m=='CIE' and mode=='iteration':
        j=next(i for i,r in enumerate(rr) if r['iteration']==12)
        assert j==4
    if m=='CIE' and mode=='prefix':assert rr[j]['iteration']==44
    k=max(i for i in range(j+1) if rr[i]['accepted'])
    x=z['x'][j];T=z['T'][k]
    assert np.array_equal(x,z['trial'][k])
    if m in ('VPD','CIE_LM','Joint'):
        pk=prefix(a,m);p=load(pk); pre=js(pk.with_suffix('.json'))
        entry=max(i for i in range(cut+1) if pre['clock'][i]['accepted'])
        assert np.array_equal(z['x'][0],p['states'][entry])
        if not k:T=p['T'][entry]
    return x,T,z['blank'],cut+j,(cut+k if k or not cut else entry)
def calc(job):
    stamp=time.perf_counter();cpu=time.process_time()
    f=training(2)[1]
    sys6=[PEC(20,300.,np.array([v])) for v in f]
    setup=time.perf_counter()-stamp
    print('start',job,time.strftime('%T'),setup,flush=True)
    for a,m,mode in job:
        fn=Z0/(f'joint_{a}.npz' if m=='Joint' and mode=='last' else f'{m}_{a}_{mode}.npz')
        if fn.exists():continue
        ti=time.perf_counter();ci=time.process_time()
        x,T,b,i,k=idx(a,m,mode); O,fr=training(a)
        den,P0,nu,E,weak=powers(O,b)
        assert weak.tolist()==[3,4,5] and np.array_equal(fr,f)
        M=[];errs=[];R=[]
        for sy,alpha in zip(sys6,fld.loss(f)):
            with t.no_grad():st=field(sy,rt(x),limit=12)
            M.append(jac(st.W[0].cpu().numpy(),alpha));errs.append(float(st.err));R.append(st.all_T[0].cpu().numpy())
        err=max(errs);rp=norm(np.stack(R)-T)/den
        assert err<1.e-7 and rp<1.e-6,(a,m,err,rp)
        w=1/(6*E);y=pack(T[:,:16]-O)*np.sqrt(w)[:,None]
        A=(np.asarray(M)*np.sqrt(w)[:,None,None]).reshape(-1,8000)
        cost=dict(err=err,replay=rp,setup=setup,time=time.perf_counter()-ti,cpu=time.process_time()-ci)
        tmp=fn.with_suffix('.tmp.npz')
        np.savez(tmp,A=A,x=x,w=w,y=y,nu=nu,cost=json.dumps(cost))
        tmp.replace(fn)
        print('done',time.strftime('%T'),a,m,mode,i,k,cost,flush=True)
        setup=0
    print('worker',job[0],time.perf_counter()-stamp,time.process_time()-cpu,flush=True)
if __name__=='__main__' and sys.argv[1]=='worker':
    order=[(a,'Joint','last') for a in [2,0,5,11,7,9,13,15]]+[(a,m,mode) for a in [2,0,5,11,7,9,13,15] for m in ('CIE','CIE_LM','Joint') for mode in ('prefix','last') if (m,mode)!=('Joint','last')]
    order.sort(key=lambda tu:0 if tu[0] in (2,0) else 1)
    calc(order[int(sys.argv[2])::3])
if __name__=='__main__' and sys.argv[1]=='extra':
    calc([(a,'CIE','iteration') for a in [2,0,5,11,7,9,13,15]][int(sys.argv[2])::3])

SCALES=('total','A5','D10','D20')
POWER='noise_floor'
NATIVE='loaded_power'
METHODS=('VPD','CIE_LM','Joint','CIE')
def filename(a,m,mode):
    if m=='VPD':
        return wave/f'{a}_{mode}.npz'
    return Z0/(f'joint_{a}.npz' if m=='Joint' and mode=='last' else f'{m}_{a}_{mode}.npz')
def matrix(v):
    # Isometry inverse on realified reciprocal upper triangles.
    z=np.zeros(v.shape[:-1]+(16,16),complex)
    z[...,I,J]=(v[...,:136]+1j*v[...,136:])/s
    z[...,J,I]=z[...,I,J]
    return z
def dotcos(a,b):
    return float((a@b)/(norm(a)*norm(b)))
def variants(A,x,T,b,O,w,y,f):
    # Recompute data terms only. Neither TV nor proposal/stopping choices are re-evaluated.
    q=A.reshape(6,272,-1)
    U=sym(O);T=sym(T[:,:16]);b=sym(b[:,:16])
    probes=np.cos(np.arange(8000)*1.018)
    z=np.einsum('fiv,v->fi',q,probes)
    z0=matrix(z/np.sqrt(w)[:,None])
    assert norm(pack(z0)*np.sqrt(w)[:,None]-z)<=norm(z)*1e-12
    H,_=tree(f)
    def adj(V):return A.T@V.reshape(-1)
    def rel(d,e):return norm(d-e)/max(norm(e),1e-30)
    # Apply H^T to residuals and to probe-image coordinates before material pullback.
    gy=rel(adj(H.T@(H@y)),adj(y));nz=rel(adj(H.T@(H@z)),adj(z))
    assert max(gy,nz)<1.e-10
    cols=[];settings=[];adj_eps=0.
    def new(label,h,col):cols.append(col);settings.append((label,h))
    new('uniform',0.,y/w[:,None])
    for h in (0.,.18,.756,2.16,5.4,12.):
        def Lh(V):return np.linalg.inv(np.eye(16)-1j*h*V)
        lt=Lh(T); tu=Lh(U)@U;th=lt@T;bh=Lh(b)@b
        r=th-tu;ltH=lt.conj().swapaxes(1,2)
        lifted=pack(ltH@r@ltH)
        direct=np.real(np.sum((lt@z0@lt).conj()*r,axis=(1,2)))
        mapped=np.sum(z*lifted,axis=1)/np.sqrt(w)
        adj_eps=max(adj_eps,rel(mapped,direct))
        new(POWER,h,lifted*np.sqrt(w)[:,None])
        new(NATIVE,h,lifted/np.sqrt(w)[:,None]/(6*ps(tu-bh))[:,None])
    assert adj_eps<1.e-9,adj_eps
    # q is the fixed square-root weighted Jacobian. The columns encode the pullbacks
    # divided by exactly that same square-root, including when weights are changed.
    bank=np.stack(cols,-1)
    V=np.stack([q[i].T@bank[i] for i in range(6)])
    S=V[:3].sum(0);Q=V[3:].sum(0)
    base=settings.index((POWER,0.))
    e=max(rel(S[:,base],adj(np.vstack([y[:3],np.zeros_like(y[3:])]))),
          rel(Q[:,base],adj(np.vstack([np.zeros_like(y[:3]),y[3:]]))))
    assert e<1e-9,e
    g1=split(S);g2=split(Q)
    # Direct product across disjoint nested spatial projections.
    check=0.
    for i in range(len(cols)):
        check=max(check,abs(S[:,i]@Q[:,i]-np.sum(g1[:,:,i]*g2[:,:,i]))/norm(S[:,i])/norm(Q[:,i]))
        assert rel(g1[:,:,i].sum(0),S[:,i])<1e-10
        assert rel(g2[:,:,i].sum(0),Q[:,i])<1e-10
    assert check<1.e-10
    stats=[]
    for j,(name,h) in enumerate(settings):
        for k,scale in enumerate(SCALES):
            s1,s2=(S,Q) if k==0 else (g1[k-1],g2[k-1])
            a=s1[:,j];c=s2[:,j]
            stats.append(dict(weight=name,h=h,scale=scale,cos=dotcos(a,c),dot=a@c,
                              strong=norm(a),weak=norm(c),net=norm(a+c),weak_rel=norm(c)/norm(a),
                              alignment_to_unloaded=dotcos(a+c,s1[:,base]+s2[:,base])))
    return stats,dict(haar_grad=gy,haar_normal=nz,haar_space=check,adjoint=adj_eps,unloaded=e)
def write(name,rows):
    with (D0/'data'/('cross_'+name+'.csv')).open('w',newline='') as dest:
        writer=csv.DictWriter(dest,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def results(partial=False):
    since=time.perf_counter();elapsed_cpu=time.process_time()
    rec=[];stats=[]
    archived={(int(e['a']),e['mode'],e['scale']):float(e['grad_alignment']) for e in read('haar_stats')}
    for a in ([2,0] if partial else IDs):
        for m in METHODS:
            for mode in (['prefix','last','iteration'] if m=='CIE' else ['prefix','last']):
                fn=filename(a,m,mode)
                if partial and not fn.exists():continue
                t0=time.perf_counter()
                with np.load(fn,allow_pickle=False) as z:
                    A=z['A'];x=z['x'];w=z['w'];y=z['y'];cost=json.loads(str(z['cost']))
                X,T,b,i,k=idx(a,m,mode)
                assert np.array_equal(X,x)
                O,f=training(a);den,po,nu,E,weak=powers(O,b)
                assert norm(w-1/(6*E))/norm(w)<1.e-12
                assert norm(pack(T[:,:16]-O)*np.sqrt(w)[:,None]-y)/norm(y)<1.e-12
                vals,checks=variants(A,x,T,b,O,w,y,f)
                if m=='VPD':
                    for v in vals:
                        if v['weight']==POWER and v['h']==0 and v['scale']!='total':
                            assert abs(archived[a,mode,v['scale']]-v['cos'])<1.e-9
                step=js(L/f'{a}_CIE.json')['aux']['k'] if m=='CIE' and mode=='last' else (44 if mode=='prefix' else 12) if m=='CIE' else i
                meta=dict(a=a,case=labels[a],method=m,stage=mode,physical_trial=i,last_accept=k,inner_attempt=step)
                rec.append(dict(**meta,reused=int(m=='VPD'),src_s=cost['time'],src_cpu=cost['cpu'],setup=cost['setup'],
                                max_field=cost['err'],relative_wave=cost['replay'],diag_s=time.perf_counter()-t0,**checks))
                stats.extend([dict(**meta,**v) for v in vals])
                del A
    def find(r):return (r['a'],r['method'],r['weight'],r['h'],r['stage'],r['scale'])
    index={find(r):r for r in stats}
    assert len(index)==len(stats)
    def sign(v):return '+' if v>0 else '-' if v<0 else '0'
    paired=[]
    for v in stats:
        if v['stage']=='last':continue
        a,m,q,h,s,ls=find(v);u=index[a,m,q,h,'last',ls]
        paired.append(dict(a=a,case=labels[a],method=m,early=s,weight=q,h=h,scale=ls,
                           start=v['cos'],end=u['cos'],change=u['cos']-v['cos'],
                           signs=sign(v['cos'])+sign(u['cos'])))
    if not partial:
        assert len(rec)==72 and len(stats)==72*4*13 and len(paired)==40*4*13
        write('states',rec);write('cosines',stats);write('pairs',paired)
        sums=[]
        for m,s in [(u,'prefix') for u in METHODS]+[('CIE','iteration')]:
            for q,h in dict.fromkeys((u['weight'],u['h']) for u in stats):
                for scale in SCALES:
                    yy=[v for v in paired if (v['method'],v['early'],v['weight'],v['h'],v['scale'])==(m,s,q,h,scale) and v['a']!=0]
                    assert len(yy)==7
                    labels0=[v['signs'] for v in yy]
                    sums.append(dict(method=m,early=s,weight=q,h=h,scale=scale,n=len(yy),
                                     pn=labels0.count('+-'),np=labels0.count('-+'),pp=labels0.count('++'),nn=labels0.count('--'),
                                     pre=np.median([v['start'] for v in yy]),last=np.median([v['end'] for v in yy]),
                                     paired_change=np.median([v['change'] for v in yy])))
        write('summary',sums)
    for q,h in [(POWER,0),(POWER,12),('uniform',0),(NATIVE,0),(NATIVE,12)]:
        for v in paired:
            if v['a'] in (0,2) and (v['scale'],v['weight'],v['h'])==('total',q,h):
                print(v['a'],v['method'],v['early'],q,h,'%.5f %.5f'%(v['start'],v['end']))
    print('resources, seconds excluding imports',time.perf_counter()-since,time.process_time()-elapsed_cpu)
if __name__=='__main__' and sys.argv[1] in ('tables','preview'):
    results(sys.argv[1]=='preview')
def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({'figure.dpi':110,'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,
                        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,
                        'svg.fonttype':'path','xtick.color':'#2A485B','ytick.color':'#2A485B'})
    with open(D0/'data/cross_cosines.csv') as f:
        values={(int(r['a']),r['method'],r['stage'],r['scale'],r['weight'],float(r['h'])):float(r['cos']) for r in csv.DictReader(f)}
    N,T,R,O='#163F6B','#0D7A67','#C44536','#C98A2C'
    palette=LinearSegmentedColormap.from_list('contrast',[R,'#FCFDFC',T])
    pretty={'VPD':'VPD','CIE':'CIE-I','CIE_LM':'CIE → LM','Joint':'Joint'}
    ms=['VPD','CIE_LM','Joint','CIE']
    def heat(ax,z,names,cols,title):
        mat=np.array(z)
        m,n=mat.shape
        ax.imshow(mat,vmin=-1,vmax=1,cmap=palette,aspect='auto',interpolation='none',rasterized=False)
        ax.set(xticks=np.arange(n),yticks=np.arange(m),xticklabels=cols,yticklabels=names)
        ax.tick_params(length=0,labelsize=8.4,pad=5);ax.xaxis.tick_top()
        ax.set_title(title,loc='left',fontsize=11,fontweight='bold',color=N,pad=11)
        for j in range(m):
            for i in range(n):
                # Render as vector rectangles in both PDF and SVG.
                ax.add_patch(plt.Rectangle((i-.5,j-.5),1,1,facecolor=palette((mat[j,i]+1)/2),
                             edgecolor='white',linewidth=1,zorder=2))
                ax.text(i,j,'0.00' if abs(mat[j,i])<.005 else f'{mat[j,i]:+.2f}',ha='center',va='center',fontsize=8.3,
                        color='white' if abs(mat[j,i])>.63 else '#17334d',zorder=3)
        for im in list(ax.images):im.remove()
        ax.set_xlim(-.5,n-.5);ax.set_ylim(m-.5,-.5)
    fig=plt.figure(figsize=(11.9,7.1))
    fig.text(.032,.951,'Strong and weak frequencies at fixed material states',color=N,fontsize=16,fontweight='bold')
    fig.text(.033,.915,'Cosine of the two physical data gradients   ·   positive = aligned    /    negative = opposed    ·   one shared weighting unless indicated',color='#405d6e',fontsize=9.5)
    early=lambda m:'iteration' if m=='CIE' else 'prefix'
    rows=[(m,k) for m in ms for k in [early(m),'last']]
    heads=[pretty[m]+('   12' if k!='last' else '   end') for m,k in rows]
    for j,a in enumerate([2,0]):
        ax=fig.add_axes([.107+.49*j,.495,.368,.316])
        mat=[[values[a,m,k,l,POWER,0.] for l in SCALES] for m,k in rows]
        heat(ax,mat,heads,['Total','6 mm','3 mm','1.5 mm'],['a   Austria  /  independent Yee','b   Austria  /  matched VIE'][j])
        for k in (1.5,3.5,5.5):ax.axhline(k,color=N,linewidth=.55,zorder=4)
    ax=fig.add_axes([.107,.121,.368,.257])
    heat(ax,[[values[a,m,'last','total',POWER,0.] for m in ms] for a in IDs[:-1]],
         [labels[a] for a in IDs[:-1]],[pretty[m] for m in ms],'c   Seven Yee targets  /  final cosine')
    ax=fig.add_axes([.597,.121,.368,.257])
    for m,c,marker in zip(ms,[N,T,O,R],['s','o','^','D']):
        hs=[0,.18,.756,2.16,5.4,12]
        ax.plot(range(6),[values[2,m,'last','total',POWER,h] for h in hs],color=c,label=pretty[m],marker=marker,lw=1.8,ms=5)
    ax.set_title('d   Change only the port loading  /  Yee Austria',loc='left',fontsize=11,fontweight='bold',color=N,pad=24)
    ax.set(xticks=range(6),xticklabels=['0','0.18','0.756','2.16','5.4','12'],yticks=[-1,-.5,0,.5,1],ylim=(-1,1.05))
    ax.tick_params(length=0,pad=4,labelsize=8.2)
    ax.grid(axis='y',color='#dce4e9',linewidth=.75);ax.axhline(0,color=N,lw=.7)
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,.988),frameon=False,fontsize=8.5,handlelength=1.6,columnspacing=1.45)
    fig.text(.032,.056,'12 marks the twelfth 20³ update attempt. CIE-I has then completed four physical checks after initialization. Joint shares the early VPD prefix.',color='#415E73',fontsize=8.9)
    fig.text(.032,.03,'Panels a–c evaluate unloaded gradients. Panel d reuses each final material, revisiting the six loading values h without taking a new step.',color='#415E73',fontsize=8.9)
    path=D0/'figures'/'cross_haar'
    for ext in ('.pdf','.svg'):fig.savefig(path.with_suffix(ext),facecolor='white')
    fig.savefig(Z0/'cross_haar.png',facecolor='white')
    plt.close(fig)
def rerun():
    import subprocess
    start=time.perf_counter()
    for batch in ['worker','extra']:
        jobs=[]
        for i in range(3):
            path=D0/'logs'/f'cross_replay_{batch}_{i}.log'
            with path.open('w') as h:
                jobs.append(subprocess.Popen([sys.executable,str(Path(__file__).resolve()),batch,str(i)],cwd=D0,stdout=h,stderr=subprocess.STDOUT))
        codes=[p.wait() for p in jobs]
        if any(codes):raise RuntimeError((batch,codes))
    results();figure()
    print('replay elapsed',time.perf_counter()-start)
if __name__=='__main__' and sys.argv[1]=='figure':figure()
if __name__=='__main__' and sys.argv[1]=='replay':rerun()
