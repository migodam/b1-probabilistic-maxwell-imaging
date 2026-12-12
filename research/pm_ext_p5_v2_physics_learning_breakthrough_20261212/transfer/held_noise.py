"""Conditional readout sensitivity. The inputs here belong only to offline scoring."""
from evaluate import *
from gallery import GROUPS
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import ncx2

def raw(z,k):
    if k=='h2':z=z[:,*np.triu_indices(4)]
    return np.r_[z.real.ravel(),z.imag.ravel()]
def joint(v,w):
    if not v or not w:return None,0.
    a,u=v;b,t=w
    rho=float(np.clip(u@t,-1,1))
    lo=max(0.,float(ndtr(a)+ndtr(b)-1))
    hi=float(min(ndtr(a),ndtr(b)))
    if hi-lo<2.e-15:return rho,hi
    if rho==1:return rho,hi
    if rho==-1:return rho,lo
    s=math.sqrt((1-rho)*(1+rho))
    def intg(z):
        return math.exp(-.5*z*z)*float(ndtr((b-rho*z)/s))/math.sqrt(2*math.pi)
    cut=min(12.,a)
    shifts=[(b+i*s)/rho for i in [-9.,-4.,0.,4.,9.]] if abs(rho)>1.e-10 else []
    points=sorted(x for x in [-6.,-3.,0.,3.,6.,*shifts] if -12.<x<cut)
    p,err=quad(intg,-12.,cut,points=points,epsabs=3.e-13,epsrel=3.e-12,limit=120)
    assert err<2.e-9 and lo-1.e-9<=p<=hi+1.e-9
    return rho,min(hi,max(lo,float(p)))

def main():
    verify()
    assert read(E7/'suggestion_seal.json')['records']==216
    scores=records('scores')
    rows=[]; pairs=[]; both=[]; pace=timer()
    for group,items in GROUPS.items():
        refs=['X','L','V','C']+(['M'] if group=='old' else [])
        for n,_ in items:
            diag={};obs={};dr={}
            with np.load(truthfile(group,n)) as z:
                for db in [70,80]:
                    vals={arm:estimates(group,n,db,arm)[2:] for arm in ['A']+refs}
                    for j,k in enumerate(['h1','h2']):
                        sig=float(z[f'{k}_sigma_{db}'])
                        truth=raw(z[k+'_clean'],k)
                        noise=(raw(z[f'{k}_{db}'],k)-truth)/sig
                        if db==70:dr[k]=noise
                        else:assert np.max(abs(dr[k]-noise))<1.e-9
                        d=len(truth)
                        assert d==(1536 if k=='h1' else 480)
                        gate=9 if j==0 else 12
                        for arm in vals:
                            v=(raw(vals[arm][j],k)-truth)/sig
                            lam=float(v@v)
                            rms=float(np.linalg.norm(v-noise)/math.sqrt(d))
                            assert abs(rms-float(unique(scores,target=n,snr=db,arm=arm)[k+'_sigma']))<1.e-7
                            p=float(ncx2.cdf(gate*gate*d,d,lam))
                            assert 0.<=p<=1.
                            rows.append(dict(group=group,target=n,arm=arm,snr=db,channel=k,
                                rms=rms,clean_rms=math.sqrt(lam/d),rms_in_mean_square=math.sqrt(1+lam/d),
                                gate=gate,observed_pass=int(rms<=gate),conditional_pass=p))
                            if arm=='A':
                                a=v;pa=p;ra=rms
                                continue
                            delta=v-a
                            mu=float((v+a)@delta)
                            sd=float(2*np.linalg.norm(delta))
                            margin=mu/sd if sd else None
                            win=float(ndtr(margin)) if sd else 0.
                            delta_observed=float((v+a-2*noise)@delta/d)
                            assert abs(delta_observed-(rms**2-ra**2))<1.e-9
                            diag[arm,k,db]=(margin,2*delta/sd) if sd else None
                            obs[arm,k,db]=int(ra<rms)
                            pairs.append(dict(group=group,target=n,reference=arm,snr=db,channel=k,
                                 ref_minus_a_squared=delta_observed,mean_difference=mu/d,
                                 sd_difference=sd/d,margin=margin,conditional_a_wins=win,
                                 observed_a_wins=obs[arm,k,db],a_pass=pa,ref_pass=p))
                    pace()
            for arm in refs:
                row=dict(group=group,target=n,reference=arm)
                for k in ['h1','h2']:
                    r,p=joint(diag[arm,k,70],diag[arm,k,80])
                    # Reverse integration order gives the same probability.
                    q=joint(diag[arm,k,80],diag[arm,k,70])[1]
                    assert abs(p-q)<2.e-9
                    row[k+'_rho']=r;row[k+'_both']=p
                    row[k+'_observed']=obs[arm,k,70]*obs[arm,k,80]
                row['all_four']=row['h1_both']*row['h2_both']
                row['observed_all_four']=row['h1_observed']*row['h2_observed']
                both.append(row)
    assert (len(rows),len(pairs),len(both))==(264,216,54)
    # repeat.py operates in complex coordinates with the opposite subtraction.
    # Check the linear average and the single-channel comparisons independently.
    previous=records('repeat_draw')
    pooled=records('repeat_material')
    for w in pairs:
        r=unique(previous,target=w['target'],ref=w['reference'],snr=w['snr'],band=w['channel'])
        assert abs(w['conditional_a_wins']-float(r['prob_A']))<1.e-9
        assert np.isclose(float(r['delta_measured']),-w['ref_minus_a_squared'],rtol=1.e-10,atol=1.e-8)
    for w in both:
        for k in ('h1','h2'):
            r=unique(pooled,target=w['target'],ref=w['reference'],band=k)
            sub=select(pairs,target=w['target'],reference=w['reference'],channel=k)
            v,t=(o['sd_difference'] for o in sub)
            avg_variance=(v*v+t*t+2*v*t*(w[k+'_rho'] or 0.))*.25
            assert np.isclose(avg_variance,float(r['sd'])**2,rtol=1.e-9,atol=1.e-12)
            assert w[k+'_both']<=float(r['prob_A'])+1.e-8
    print('Cross-checked single-draw and average variance in complex coordinates')
    for name,data in [('held_repeat' ,rows),('held_rank',pairs),('held_joint',both)]:write_csv(E7/(name+'.csv'),data)
    print('Conditional held readouts and pair rankings',len(rows),len(pairs),len(both))
if __name__=='__main__':main()
