"""Sealed offline scoring and independent inverse checks for every observation."""
from array_paths import *
from _tmtt_bm import verify_grounded,verify_upper
from scipy.sparse.csgraph import connected_components
from numpy.linalg import norm,solve
import itertools
from collections import defaultdict


def sym(y):return (y+y.T)*.5


def rel(y,x):return 100*norm(y-x)/max(norm(x),1.e-30)


def predict(M,Y):
    n=len(Y)
    return solve((M[n:,:n]@Y+M[n:,n:]).T,(M[:n,:n]@Y+M[:n,n:]).T).T


def decode(M,W):
    n=len(W)
    return solve(M[:n,:n]-W@M[n:,:n],W@M[n:,n:]-M[:n,n:])


def graph_orbit(bridge):
    adj=abs(bridge)>1.e-10
    np.fill_diagonal(adj,False)
    parts,labels=connected_components(adj,directed=False)
    assert parts<=4
    orientations=np.array([(1,)+t for t in itertools.product((1,-1),repeat=parts-1)])[:,labels]
    return parts,orientations


def edge_check(C,s):
    # A path forest can satisfy every nonzero edge. An odd-parity complete
    # ring sacrifices a single minimum-magnitude edge. Direct exact comparisons.
    n=len(C);i,j=np.nonzero(C)
    assert np.all(np.minimum(abs(i-j),n-abs(i-j))==1) and np.all(abs(s)==1)
    w=C[np.arange(n),(np.arange(n)+1)%n]
    lost=abs(w[w*s*np.roll(s,-1)<0])
    penalty=0.
    if np.prod(np.sign(w))==-1:
        penalty=min(abs(w))
        optimal=len(lost)==1 and lost[0]==penalty
    else:optimal=not len(lost)
    return int(optimal),4*max(0.,sum(lost)-penalty)/max(1.e-50,sum(abs(C.ravel())))


def matched_level(n,f,ff):
    if ff==0:return ''
    I=np.eye(n);D=I-np.roll(I,1,axis=0)
    Y=2j*np.pi*f*50*ff*1.e-15*(D.T@D)
    # Matched reference transmission of this shunt alone.
    return 20*np.log10(abs(solve(2*I+Y,2*I)[0,1]))


def score(r,Q,e,src,lab,known,actual):
    tag=e['prefix']
    take=lambda name:Q[tag+name]
    row=dict(**r)
    row.update(e)
    n=int(r['n']);f=float(r['frequency_ghz'])*1e9
    Mb=known['frames'][int(r['ib'])];Mt=known['frames'][int(r['it'])]
    u=known['u'];W=lab['waves'][int(src['iw'])];T=lab['target'][int(src['it'])]
    H=known['held'][int(src['it'])]
    m=lab['heldloads']
    parts,orbit=graph_orbit(actual[-1])
    before=predict(Mb,0*u);ot=predict(Mt,0*u);after=predict(Mt,u)
    assert rel(T-after,known['target_noise'])<1e-7
    assert rel(W[0]-before,known['noise'][0])<1e-7
    assert rel(W[-1]-predict(Mb,actual[-1]),known['noise'][-1])<1e-7
    oracle=decode(Mt,T)-decode(Mb,W[0])
    assumed=decode(Mb,T)-decode(Mb,W[0])
    dy=after-ot
    row.update(components=parts,delta_wave_rms=norm(dy)/n,
         parent_snr_db=20*np.log10(norm(dy)/n/float(r['sigma'])),
         pair_snr_db=20*np.log10(norm(dy)/norm(known['target_noise']-known['noise'][0])),
         drift_fraction=norm(ot-before)/norm(dy),matched_db=matched_level(n,f,float(r['ff'])),
         known_frame_pct=rel(oracle,u),assume_shared_pct=rel(assumed,u))
    if e['status']!='finite':
        row.update(pass_joint=0)
        return row
    M=take('M');yh=take('delta_y');h=take('held_waves')
    b=decode(M,W[0]);t=decode(M,T)
    up=sym(t)-sym(b)
    hp=np.stack([predict(M,sym(t)+L) for L in m])
    row.update(replay_y_pct=rel(up,yh),replay_h_pct=rel(hp,h))
    if e['method']=='native':
        raw_y=take('raw_delta_y');raw_h=take('raw_held_waves')
        row.update(raw_u_pct=rel(raw_y,u),raw_held_pct=rel(raw_h[0],H[0]),raw_cross_pct=rel(raw_h[1],H[1]))
    else:
        s=take('signs');C=take('C')
        opt,gap=edge_check(C,s)
        upper=verify_upper(C,take('dual_factor'),take('dual_int'),float(e['scale']))
        strict=verify_grounded(C,s,take('ground_factor'))>0
        assert upper==float(e['upper']) and int(strict)==int(e['strict'])
        assert not strict or opt
        assert np.all(np.diff(take('trace'))<0)
        L=take('L');D=Mb[n:,n:]/np.sqrt(2.)
        corr=(D.conj().T@L)/(norm(D,axis=0)[:,None]*norm(L,axis=0)[None,:])
        orientation=s*np.where(np.real(np.diag(corr))>=0,1.,-1.)
        full=np.all(orientation==orientation[0])
        mis=np.min(np.sum(orientation*orientation[0]!=orbit,axis=1))
        row.update(exact_opt=opt,binary_regret=gap,label_count=int(sum(np.argmax(abs(corr),axis=0)==np.arange(n))),
                   full_match=int(full),component_match=int(mis==0))
    dyerr=rel(yh,u);he=rel(h[0],H[0]);ce=rel(h[1],H[1])
    q=min(rel(yh,u*v[:,None]*v) for v in orbit)
    row.update(u_pct=dyerr,q_pct=q,held_pct=he,cross_pct=ce,pass_joint=int(dyerr<=10 and max(he,ce)<=1))
    return row


def regression(rows):
    prior={(int(t['n']),int(t['dut']),int(t['k']),int(t['length_mm'])):t for t in read(HERE/'parent_90.csv')}
    hist={(int(t['dut']),t['graph'],int(t['mult'])):t for t in read(HERE/'p3v2_600.csv') if float(t['frequency_ghz'])==6}
    out=[]
    for r in rows:
        if int(r['frequency_ghz'])!=6 or r['condition']!='nominal':continue
        k=tuple(int(r[p]) for p in ('n','dut','k','length_mm'))
        if r['method']=='native' and k in prior:
            a=prior[k]
            out.append(dict(observation_id=r['observation_id'],family='mother',method='native_raw',
                        du_pp=r['raw_u_pct']-float(a['raw_u_pct']),dh_pp=(r['raw_held_pct']-
                            float(a['raw_held_pct'])) if a['raw_held_pct'] else '',
                        doracle_pp=r['known_frame_pct']-float(a['oracle_pct'])))
        if k[0]==64 and k[2:]==(2,12):
            a=hist[k[1],'ring',1];m=r['method']
            out.append(dict(observation_id=r['observation_id'],family='p3v2',method=m,
                        du_pp=r['u_pct']-float(a[m+'_u_pct']),dh_pp=r['held_pct']-float(a[m+'_held_pct']),
                        dcross_pp=r['cross_pct']-float(a[m+'_cross_pct'])))
    assert len(out)==120
    write(HERE/'overlap.csv',out)


def run():
    order=read(HERE/'conditions.csv')
    obs={r['observation_id']:r for r in order}
    indices=read(LEGAL/'index.csv')
    assert len(obs)==len(indices)==1180
    groups=sorted(set(t['group'] for t in indices))
    assert len(groups)==540
    for g in groups:
        for suffix in ('.csv','.npz'):
            if not (END/(g+suffix)).exists():raise RuntimeError('Finish all predictions first')
    rows=[]
    for k,(g,z) in enumerate(itertools.groupby(indices,key=lambda r:r['group'])):
        source={r['observation_id']:r for r in z}
        legal=load(LEGAL/(g+'.npz'));truth=load(HIDDEN/(g+'.npz'));Q=load(END/(g+'.npz'))
        actual={t['iw']:legal['loads'][int(t['iy'])] for t in source.values()
                if obs[t['observation_id']]['report']=='known'}
        for r in read(END/(g+'.csv')):
            oid=r['observation_id'];src=source[oid]
            rows.append(score(obs[oid],Q,r,src,legal,truth,actual[src['iw']]))
        if k%80==0:print(k,len(rows),flush=True)
    assert len(rows)==len({(r['observation_id'],r['method']) for r in rows})==2360
    write(HERE/'results.csv',rows)
    regression(rows)
    print('Replayed',len(rows),'arms')


if __name__=='__main__':run()
