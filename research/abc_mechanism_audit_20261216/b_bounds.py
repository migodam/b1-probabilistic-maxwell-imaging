"""Evaluate every stored, complete S1 certificate at the saved fields.
No new search or optimization. Costs use an orthonormal projector and the compressed
tail, with an explicit uncompressed check at each maximizing switch code.
"""
from b_model import *
from b_cuts import archive_replay

def record_of(path,**want):
    rows=[row for row in csvrows(path) if all(row[k]==str(v) for k,v in want.items())]
    assert len(rows)==1,(path,want)
    return rows[0]

class Fixed:
    def __init__(self,solver,bg,mode,origin,path):
        self.key=f'{solver}_{bg}_{mode}_{origin}'
        self.meta=dict(certificate=self.key,solver=solver,background=bg,method=mode,origin=origin,
                       path=path.relative_to(ROOT).as_posix())
        self.prior=max(MULT[mode],0)
        src=self.src=load(path)
        if origin=='mixture':
            D=(src['D']+1e-10*np.eye(512))/(1.+2e-10)
            dd,U=la.eigh(D)
            assert dd.min()>0 and dd.max()<1 and la.norm(D-D.T)<1e-13
            self.R=(U*np.sqrt(1-dd))@U.T
            self.trace=np.trace(D)
            self.X=np.zeros((120,512))
            self.projector=False
            ortho=np.nan
        else:
            P=src['P']
            ortho=la.norm(P.T@P-np.eye(P.shape[1]))
            assert ortho<1e-10
            # Interpret D as the exact projector on span(P), even with rounded input.
            self.U=la.qr(P,mode='economic')[0]
            D=self.U@self.U.T
            dd=la.eigvalsh(D)
            assert dd.min()>-1e-12 and dd.max()<1+1e-12
            self.trace=P.shape[1]
            self.X=src['X']
            self.projector=True
            if mode=='known':assert not np.any(self.X)
        self.extra=self.prior*la.norm(self.tail(self.X))**2
        self.meta.update(trace_D=self.trace,D_min=dd[0],D_max=dd[-1],Q_min=1-dd[-1],Q_max=1-dd[0],
                         P_input_orth_F=ortho,projector=int(self.projector),prior=self.prior,prior_term=self.extra,
                         X_F=la.norm(self.X))
        self.costs=[]
        self.maxima=[]
        self.argmax=[]
        self.direct=[]
        self.empirical=[]
        self.origin=origin
        self.mode=mode

    def tail(self,J):
        return J-(J@self.U)@self.U.T if self.projector else J@self.R

    def compute(self,M,W0,f):
        H=np.vstack([W0,self.X]) if self.mode!='known' else W0
        R=self.tail(H)
        L=la.qr(R.conj().T,mode='r')[0][:len(H)].conj().T
        # Frobenius norm of (A+B X) Q^(1/2) from a factor of the row Gram.
        cost=np.empty(6561)
        for i in range(0,len(cost),256):
            z=M[i:i+256,:,:len(H)].reshape(-1,len(H))@L
            val=(abs(z)**2).reshape(-1,10*len(H)).sum(1)
            cost[i:i+len(val)]=val
        imax=int(np.argmax(cost))
        J=M[imax,:,:len(H)]@H
        err=abs(la.norm(self.tail(J))**2-cost[imax])
        assert err<1e-8
        slot=len(self.costs)
        if 'costs' in self.src:
            dif=np.max(abs(cost-self.src['costs'][slot]))
        elif 'maxcost' in self.src:
            k=np.argmin(self.src['bounds'])
            dif=abs(cost[imax]-self.src['maxcost'][slot,k])
            assert imax==int(self.src['maxat'][slot,k])
        else:dif=np.nan
        assert np.isnan(dif) or dif<1e-8
        self.argmax.append(imax)
        self.costs.append(cost)
        self.maxima.append(cost[imax])
        self.direct.append(err)
        self.empirical.append(dif)
        return dict(certificate=self.key,MHz=f,states=len(cost),maximum=cost[imax],argmax=imax,
                    code=code(CODES[imax]),runner_up_gap=cost[imax]-np.partition(cost,-2)[-2],
                    versus_stored=dif,versus_direct=err)

    def check(self):
        s,b=self.meta['solver'],self.meta['background']
        if self.origin=='absolute':
            row=record_of(ABS/'data/bounds.csv',solver=s,background=b,assembly=self.mode)
            check=record_of(ABS/'data/trace_check.csv',solver=s,background=b,method=self.mode)
            assert abs(float(row['bound'])-float(check['recomputed']))<1.e-8
            assert [int(row['arg'+str(j)]) for j in range(4)]==self.argmax
            assert np.max(abs(np.array([float(row['max'+str(j)]) for j in range(4)])-self.maxima))<1e-8
        elif self.origin=='design':
            row=record_of(PRE/'data/joint/witness.csv',prior=MULT[self.mode])
            assert [int(q) for q in row['max_codes'].split()]==self.argmax
        else:
            row=record_of(OLD/'data/all_bounds.csv',solver=s,background=b,assembly=self.mode,
                          method='mixture' if not self.projector else 'projector')
            assert [int(row['arg_'+str(j)]) for j in range(1,5)]==self.argmax
            assert np.max(abs(np.array([float(row['max_'+str(j)]) for j in range(1,5)])-self.maxima))<1.e-8
        y=self.trace+self.extra+20.*sum(self.maxima)
        assert abs(y-float(row['bound']))<1e-7 and int(np.floor(y+EPS))==int(row['cap'])
        self.meta.update(states=4*6561,tail=20.*sum(self.maxima),bound1=y,cap1=int(np.floor(y)),
                         archived=float(row['bound']),absolute_error=abs(y-float(row['bound'])),
                         max_full_error=max(self.direct),max_archived_cost_error=max(self.empirical))
        return self.meta

def rescan():
    rows=[];peaks=[];cost={}
    cuts=[];cutmax=[];basis={}
    for solver,bg in product(SOLVERS,['empty','sphere']):
        family=[Fixed(solver,b,mode,origin,path)
                for b,mode in SCENES if b==bg for origin,path in certpaths(solver,bg,mode).items()]
        ops=[]
        for f in TONES:
            t=time.monotonic()
            y=field(solver,'S1',f)
            M=np.empty((6561,10,78 if bg=='empty' else 198),complex)
            for k in range(0,len(M),144):
                M[k:k+144]=act(y,f,CODES[k:k+144],bg)
            for spec in family:
                peaks.append(spec.compute(M,W(y,bg),f))
            if bg=='sphere':ops.append((M,W(y,bg)))
            del M
            print('Rescanned',solver,bg,f,'MHz',len(family),'complete certificates',round(time.monotonic()-t,3),'s',flush=True)
        for spec in family:
            rows.append(spec.check())
            cost[spec.key]=np.stack(spec.costs)
        if ops:
            block,points,vectors=archive_replay(family,ops)
            cuts+=block
            cutmax+=points
            basis.update(vectors)
        del ops
    np.savez(OUT/'s1_cuts.npz',**basis)
    write('cut_maxima',cutmax)
    np.savez(OUT/'s1_costs.npz',**cost)
    write('certificates',rows);write('maxima',peaks);write('archived_cuts',cuts)
    return rows,cuts

def envelope(rows,s,bg,target,tau,kind='effective'):
    # The same (D,X) is feasible at L=0 even if X was selected at L=3I.
    # Keep the original, weaker L=3I implication separately.
    candidates=[]
    for q in rows:
        if q['solver']!=s or q['background']!=bg:continue
        if target=='known' and q['method']!='known':continue
        if target=='soft' and q['method']=='removed':continue
        if kind=='nominal' and (q['method']!=target or q['origin']!='absolute'):continue
        if kind=='archive' and q['origin']!='absolute':continue
        add=0. if kind=='effective' and target=='removed' else q['prior_term']
        value=q['trace_D']+(q['tail']+add)/tau**2
        candidates.append((value,q['certificate']))
    return min(candidates)
