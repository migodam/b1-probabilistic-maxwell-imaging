"""Read-only B1 audit of the release. No fitting, root writes, or new search."""
from b_model import *

def verify():
    inventory()
    read=lambda stem:csvrows(DATA/f'B_{stem}.csv')
    def same(a,b,tol=1e-8):
        assert abs(float(a)-float(b))<tol,(a,b)
    # Decode the recorded commands, reconstruct both powers including the 16³ sphere.
    bank={}
    for r in read('schedule'):
        assert len(r['code'])==8 and set(r['code'])<=set('012')
        key=(r['solver'],r['family'],r['layout'],int(r['MHz']))
        bank.setdefault(key,[]).append((list(map(int,r['code'])),float(r['dwell'])))
    assert len(bank)==80
    for r in read('echo'):
        s,g,n,f=r['solver'],r['family'],r['layout'],int(r['MHz'])
        c,w=map(np.array,zip(*bank[s,g,n,f]))
        cc,ww=commands()[s,g,n,f]
        assert np.array_equal(c,cc) and np.array_equal(w,ww)
        assert cmdhash(c,w)==(r['code_hash'],r['dwell_hash'])
        p=w@powers(field(s,n,f),f,c)/20.
        same(p[0]/targets()[f][0]-1,r['first_error'])
        same(p[1]/targets()[f][1]-1,r['sphere_error'])
    print('Commands and dual echoes verified at all',len(bank),'settings')
    # Original cost arrays. Four independent upper envelopes from the saved rows.
    cert={r['certificate']:r for r in read('certificates')}
    cuts={r['certificate']:r for r in read('archived_cuts')}
    assert len(cert)==16 and len(cuts)==828
    cost=load(OUT/'s1_costs.npz')
    proj=load(OUT/'s1_cuts.npz')
    for name,r in cert.items():
        y=cost[name]
        assert y.shape==(4,6561)
        same(y.max(1).sum()*20,r['tail'])
        same(float(r['trace_D'])+float(r['tail'])+float(r['prior_term']),r['archived'])
    mt={}
    for r in read('maxima')+read('cut_maxima'):
        ix=int(r['argmax'])
        assert code(CODES[ix])==r['code']
        mt[r['certificate'],int(r['MHz'])]=r
    for name,r in cuts.items():
        stem,k=name.rsplit('_k',1)
        j=list(proj[stem+'_cuts']).index(int(k))
        y=proj[stem+'_maxima'][:,j]
        same(y.sum()*20,r['tail'])
        same(int(k)+y.sum()*20+float(r['prior_term']),r['archived'])
        for i,f in enumerate(TONES):
            same(y[i],mt[name,f]['maximum'])
            assert int(mt[name,f]['argmax'])==proj[stem+'_indices'][i,j]
    # Direct 512-coordinate residual at every winning code, independent of the
    # nested tail evaluation. Read the old files to recover X without recomputation.
    both={**cert,**cuts}
    winners=set()
    rows=read('threshold')
    assert len(rows)==64
    for r in rows:
        s,g,t=r['solver'],r['family'],float(r['tau'])
        assert r['echo_status']=='matched'
        a=load(OUT/f'{s}_{g}_S2.npz')
        rank=int(np.sum(a['qr_removed']>=t))
        assert rank==int(r['S2_rank'])
        for kind in ('known','removed'):
            name=r['S1_'+kind+'_certificate']
            winners.add(name)
            y=min(float(v['trace_D'])+float(v['tail'])/t**2 for v in both.values()
                  if v['background']=='sphere' and v['solver']==s and (kind=='removed' or v['method']=='known'))
            same(y,r['S1_'+kind+'_U'])
            z=both[name]
            same(float(z['trace_D'])+float(z['tail'])/t**2,y)
            gap=rank-int(np.floor(y+EPS))
            assert gap==int(r['gap_'+kind])==int(r['gap_'+kind+'_low'])==int(r['gap_'+kind+'_high'])
    err=[]
    for name in sorted(winners):
        stem=name.rsplit('_k',1)[0] if name in cuts else name
        z=cert[stem]
        src=load(ROOT/z['path'])
        k=int(both[name]['trace_D'])
        V=proj[stem+'_V'][:,:k] if name in cuts else src['P']
        # Do not rely on orthonormality to compute this projection.
        pinv=la.solve(V.T@V,V.T,assume_a='pos')
        for f in TONES:
            m=mt[name,f]
            c=CODES[[int(m['argmax'])]]
            y=field(z['solver'],'S1',f)
            a=act(y,f,c,'sphere')[0]
            J=a[:,:78]@W(y,'sphere')+a[:,78:]@src['X']
            err.append(abs(la.norm(J-(J@V)@pinv)**2-float(m['maximum'])))
    assert max(err)<1.e-8
    print('All 828 archived cuts and 16 stored pairs verified. Direct checks',len(err),'max discrepancy',max(err))
    # S2 cross transfer can be evaluated using the right singular systems alone.
    rows=read('subspace')
    for r in rows:
        g,k=r['family'],int(r['k'])
        n,m=[load(OUT/f'{s}_{g}_S2.npz') for s in SOLVERS]
        V,U=n['Vt'][:k],m['Vt'][:k]
        angles=np.rad2deg(np.arccos(np.clip(la.svdvals(U@V.T),0,1)))
        same(np.max(angles),r['max_deg'])
        same(np.median(angles),r['median_deg'])
        for label,w,b in [('RWG_to_P7',V,m),('P7_to_RWG',U,n)]:
            yy=la.svdvals(b['sphere_removed'][:,None]*(b['Vt']@w.T))
            same(yy[-1],r[label+'_sigma_min'])
            assert np.sum(yy>=1.)==int(r[label+'_rank'])
    print('S2 QR ranks, threshold counts, principal angles and bidirectional transfer verified')
    assert len(read('plan_map'))==160
    for item in read('summary'):
        s,g=item['solver'],item['family']
        a=load(OUT/f'{s}_{g}_S2.npz')
        v=a[item['background']+'_'+item['assembly']]
        n=int(np.sum(v>=1.))
        assert n==int(item['S2_rank'])
        same(v[n-1],item['S2_last']);same(v[n],item['S2_next'])
    print('All 40 four-tone readouts and 160 specification rows verified')

if __name__=='__main__':
    begin=time.monotonic();verify()
    print('Elapsed',time.monotonic()-begin,'s')
