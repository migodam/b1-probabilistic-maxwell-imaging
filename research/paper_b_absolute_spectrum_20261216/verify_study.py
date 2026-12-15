"""Replay from stored field arrays and the published command CSV. No schedule search."""
from certify import *
from balance import system
def rows(name):
    with (DATA/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def check_schedules():
    bank={}
    for r in rows('schedule'):
        bank.setdefault((r['plan'],r['layout'],float(r['GHz'])),[]).append((list(map(int,r['code'])),float(r['dwell'])))
    recovered={}
    for k,records in bank.items():
        c,w=map(np.array,zip(*records))
        assert len(np.unique(c,axis=0))==20 and w.min()>=.035-1e-10 and abs(w.sum()-20)<1e-9
        recovered[k]=c,w
    q=[];mx=0.
    for r in rows('echo_check'):
        if r['complete']!='1':continue
        p,t,f=r['plan'],r['solver'],float(r['GHz'])
        signals=[]
        for n in ARP:
            c,w=recovered[p,n,f];a=get(t,n,f)
            power=h.powers(a['z'],a['z16'],f,c)
            signals.append(w@power/20.)
        y=np.array(signals)
        z=np.array([r['first1'],r['sphere1'],r['first2'],r['sphere2']],float)
        err=max(np.max(abs(y[0]/y[1]-1)),np.max(abs(y.ravel()/z-1)))
        if r['policy'] in ['history','recalibrated','capped']:err=max(err,np.max(abs(y/cb.target[f]-1)))
        mx=max(mx,err)
        q.append(dict(plan=p,solver=t,GHz=f,error=err))
    assert mx<1e-9
    record('replay.csv',q)
    for n,f in product(ARP,FOUR):
        ref=None
        for p,a,g in bank:
            if a!=n or f!=g or not p.startswith('Shared_'):continue
            codes=recovered[p,n,f][0]
            if ref is not None:assert np.array_equal(codes,ref)
            ref=codes
    for n,f in product(ARP,FOUR):
        z=[recovered[p,n,f] for p,a,g in bank if p.startswith('Limit4_') and a==n and g==f]
        for c,w in z:
            assert np.array_equal(z[0][0],c) and max(w)<=4+1e-9
    return mx,recovered
def separation():
    err=[]
    for r in rows('balance'):
        if not r['direction']:continue
        t=r['solvers'].split('+');A,b=system(t,float(r['GHz']),r['policy'])
        u=np.fromstring(r['direction'],sep=' ')
        z=sum(y.max() for y in np.split(u@A,2))
        g=u@b-z
        assert g>0 and abs(g-float(r['separation']))<1e-9 and la.norm(u,1)<1.000001
        err.append(g)
    return len(err),min(err)
def check_upper(item):
    p=item['solver'];bg=item['background'];method=item['assembly']
    payload=load(BOUNDS/f'{p}_{bg}_{method}.npz');P=payload['P'];X=payload['X']
    assembly=method!='known'
    cost=[];mx=0.;arg=[]
    for j,f in enumerate(FOUR):
        inp=profile(p,'S1',f,bg,assembly)
        H=np.vstack([inp['W'],X]) if assembly else inp['W']
        R=H-(H@P)@P.T
        T=R@R.conj().T
        # Tr(M R R^H M^H), independent of QR tail evaluation.
        allcost=[]
        for c in np.array_split(h.CODES,45):
            M=(jb.raw if assembly else known_matrix)(f,inp,c)
            val=np.sum(((M@T)*M.conj()).real,axis=(1,2))
            allcost.extend(val)
        allcost=np.asarray(allcost);cost.append(allcost.max());arg.append(int(np.argmax(allcost)))
        mx=max(mx,np.max(abs(allcost-payload['costs'][j])))
    y=float(P.shape[1]+20*sum(cost)+payload['prior']*la.norm(X-X@P@P.T)**2)
    assert abs(y-float(item['bound']))<1.e-6 and mx<1.e-6 and int(item['cap'])==int(np.floor(y+1e-6))
    return dict(solver=p,background=bg,method=method,states=26244,recomputed=y,max_trace_error=mx)
def check_rank(rec):
    q=[]
    for item in rows('strict'):
        t=item['solver'];p=item['plan'];bg=item['background'];ast=item['assembly']
        if ast=='soft':continue
        if not (p.startswith(('Shared_','Limit4_')) or (p.endswith('_history') and t in ('RWG','P6','P7','A6','A7'))):continue
        J=[];B=[]
        for f in FOUR:
            c,w=rec[p,'S2',f]
            m=profile(t,'S2',f,bg,ast=='removed')
            M=(jb.raw if ast=='removed' else known_matrix)(f,m,c)*np.sqrt(w[:,None,None])
            J.append(M[:,:,:78].reshape(-1,78)@m['W'])
            if ast=='removed':B.append(M[:,:,78:].reshape(-1,120))
        A=d.real(np.vstack(J))
        if B:
            U,R=la.qr(d.real(np.vstack(B)),mode='economic')
            A=A-U@(U.T@A)
        s=la.svdvals(A);cap=int(item['cap'])
        assert (s>=1).sum()==int(item['rank']) and abs(s[cap]-float(item['sigma_next']))<1e-7
        q.append(dict(plan=p,solver=t,background=bg,assembly=ast,rank=int((s>=1).sum()),cap=cap,sigma=s[cap]))
    record('rank_check.csv',q)
def run():
    e,rec=check_schedules();count,g=separation()
    print('power replay',e,'separations',count,'smallest',g,flush=True)
    check_rank(rec)
    z=[]
    for x in rows('bounds'):
        if x['solver'] not in ['RWG','A6','A7','P6','P7']:continue
        z.append(check_upper(x))
        print('bound',z[-1],flush=True)
    record('trace_check.csv',z)
if __name__=='__main__':run()
