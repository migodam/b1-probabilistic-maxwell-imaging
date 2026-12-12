"""Conditional sensitivity of the paired difference to a new independent held-wave readout.
No access to the online solver. Both SNRs share their standardized noise vector."""
from evaluate import *
from gallery import GROUPS
def rms(x):return float(np.linalg.norm(x)/np.sqrt(2*x.size))
def vector(key,v):
    if key=='h1':return v.reshape(-1)
    return v[:,*np.triu_indices(4)].reshape(-1)
def direction(z):return 'A' if z<0 else ('ref' if z>0 else 'tie')
def pair(items):
    diff=0.;observed=0.;d=0.;m=None;prev=None
    for x,h,b,t,s in items:
        e=(x-t)/s;f=(h-t)/s;noise=(b-t)/s
        m=2*e.size
        diff+=float(np.vdot(e-f,e+f).real/m)
        observed+=float(np.vdot(e-f,e+f-2*noise).real/m)
        d+=(e-f)
        if prev is not None:assert np.max(abs(noise-prev))<1.e-9
        prev=noise
    n=len(items)
    mean0=diff/n;seen=observed/n
    width=float(2*np.linalg.norm(d)/(m*n))
    assert abs(seen-mean0+2*float(np.vdot(d,prev).real)/(m*n))<1.e-7*max(1.,abs(mean0))
    data=dict(n_conditions=n,nreal=m,delta_measured=seen,delta_mean=mean0,sd=width,
              lo95=mean0-1.95996398454*width,hi95=mean0+1.95996398454*width,
              archive_winner=direction(seen),noise_free_winner=direction(mean0))
    if width>0.:
        p=.5*math.erfc(mean0/width/math.sqrt(2))
        data.update(prob_A=p,flip_observed=(1-p if seen<0 else p if seen>0 else None))
    else:
        assert abs(seen)<1.e-12 and abs(mean0)<1.e-12
        data.update(prob_A=0.,flip_observed=None)
    return data
def main():
    verify()
    scores=records('scores')
    by=[];groups=[];pieces=[]
    pace=timer()
    for g,cases in GROUPS.items():
        for name,_ in cases:
            with np.load(truthfile(g,name)) as gt:
                a={(arm,s):estimates(g,name,s,arm)[2:] for arm in (['A','X','L','C','V','M'] if g=='old' else ['A','X','L','C','V']) for s in (70,80)}
                for j,k in enumerate(('h1','h2')):
                    clean=vector(k,gt[k+'_clean'])
                    for sn in (70,80):
                        z=a['A',sn][j]
                        delta=z-gt[f'{k}_{sn}']
                        sig=float(gt[f'{k}_sigma_{sn}'])
                        if k=='h1':
                            sectors={f'{freq:.2f}/P{p+1}':delta[f,:,p,:].flatten()/sig for f,freq in enumerate(FIT_FREQS) for p in range(2)}
                        else:
                            b,c=np.triu_indices(4)
                            sectors={label:delta[:,b[mask],c[mask]].flatten()/sig for label,mask in [('4.60/diagonal',b==c),('4.60/cross',b<c)]}
                        tot=sum(np.linalg.norm(v)**2 for v in sectors.values())
                        for tag,v in sectors.items():
                            pieces.append(dict(group=g,target=name,snr=sn,band=k,sector=tag,n=v.size,
                                               error_sigma=rms(v),share=float(np.linalg.norm(v)**2/tot)))
                    for peer in (['X','L','V','C','M'] if g=='old' else ['X','L','V','C']):
                        meta=dict(group=g,target=name,band=k,ref=peer)
                        queue=[]
                        for sn in (70,80):
                            q=(vector(k,a['A',sn][j]),vector(k,a[peer,sn][j]),vector(k,gt[f'{k}_{sn}']),clean,float(gt[f'{k}_sigma_{sn}']))
                            r=pair([q]);queue.append(q)
                            vals=[float(unique(scores,group=g,target=name,snr=sn,arm=arm)[k+'_sigma'])**2 for arm in ('A',peer)]
                            assert np.isclose(vals[0]-vals[1],r['delta_measured'],atol=1.e-7,rtol=1.e-8)
                            by.append(dict(**meta,snr=sn,**r))
                        groups.append(dict(**meta,**pair(queue)))
                pace()
    write_csv(E7/'repeat_draw.csv',by);write_csv(E7/'repeat_material.csv',groups);write_csv(E7/'wave_components.csv',pieces)
    out=[]
    for g,band,ref in sorted(set((q['group'],q['band'],q['ref']) for q in groups)):
        a=select(groups,group=g,ref=ref,band=band)
        assert len(a)==6
        out.append(dict(group=g,band=band,ref=ref,n=len(a),wins=sum(q['delta_measured']<0 for q in a),
            clean_wins=sum(q['delta_mean']<0 for q in a),reliable_wins=sum(q['hi95']<0 for q in a),
            reliable_losses=sum(q['lo95']>0 for q in a),ties=sum(q['sd']==0 for q in a),
            switch=sum(q['archive_winner']!=q['noise_free_winner'] for q in a)))
    write_csv(E7/'repeat_summary.csv',out)
    print('conditional wave repeats',len(by),len(groups),'wave contributions',len(pieces))
if __name__=='__main__':main()
