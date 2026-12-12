"""Offline only. Resolve errors against the stored nominal and perturbed switch counterfactuals."""
from offline import *
from contract import load_states

def waves(s,g):
    return {'h1':np.array([held_probe_response(a,b) for a,b in zip(s[:4],g[:4])]).ravel(),
            'h2':take_upper(coded(s[4,:16,:16],g[4]))}
def rms(x):return float(np.sqrt(np.mean(np.abs(x)**2)))
def analyse():
    check()
    with np.load(SRC/'legal/design.npz') as d:code=d['codes']
    rows=[]
    results={(r['target'],int(r['snr']),r['arm']):r for r in getcsv(E/'scores.csv') if r['stage']=='fine'}
    for obj in TARGETS:
        with np.load(SRC/'vault'/f'{obj}.npz') as z:
            S=z['fine_s']
            nominal=waves(S,design()[0])
            actual=waves(S,[load_states(code,f,z['tolerance']) for f in FREQUENCIES])
            for k in ('h1','h2'):
                flat=(lambda a:a.ravel()) if k=='h1' else take_upper
                clean=flat(z[k+'_clean'])
                closure=rms(clean-actual[k])
                assert closure<2e-12
                dev={}
                for db in (70,80):
                    obs=flat(z[f'{k}_{db}'])
                    sig=float(z[f'{k}_sigma_{db}'])*np.sqrt(2)
                    dev[db]=(clean-obs)/sig
                    for arm in ('C','INIT','A'):
                        with np.load(J/'panel'/f'{obj}_{db}_{arm}.npz') as f:out=flat(f['fine_'+k])
                        parts={'solution':out-nominal[k],'switch':nominal[k]-clean,'noise':clean-obs}
                        total=out-obs
                        cross=float(sum(2*np.vdot(a,b).real/len(a)
                                     for i,a in enumerate(parts.values()) for b in list(parts.values())[:i]))
                        assert abs(rms(total)**2-sum(rms(x)**2 for x in parts.values())-cross)<1e-15
                        assert abs(rms(total)/sig-float(results[obj,db,arm][k+'_sigma']))<1.e-10
                        row=dict(target=obj,snr=db,arm=arm,wave=k,n=len(total),sigma_complex=sig,
                                 load_replay_rms=closure,cross_mean_square=cross,cross_sigma2=cross/sig**2)
                        for t,x in dict(**parts,total=total,nominal_gt=nominal[k]-obs).items():
                            row[t+'_rms']=rms(x)
                            row[t+'_sigma']=rms(x)/sig
                        rows.append(row)
                assert rms(dev[70]-dev[80])<1e-10
    write_csv(E/'residual_sources.csv',rows)
    return results
def chart(results):
    from panels import header,save,INK,GRAY,TEAL,LABEL,plt,Rectangle
    fig=plt.figure(figsize=(12.6,6.75))
    header(fig,'PREDICTION','Which targets meet all four limits?',
           'Each row is one physical object. Shading marks the predeclared limit for that metric. The two noise levels share the same noise draw.',
           'A   /   final state   /   repeat-grid IoU')
    axis=fig.add_axes([.052,.16,.895,.645])
    axis.set(xlim=(-2.32,8.38),ylim=(-.05,7.89))
    axis.axis('off')
    limits=[('rel_l2',.30,'Rel-L2 ≤ .30'),('iou_30',.70,'IoU ≥ .70'),('h1_sigma',9.,'H1 ≤ 9σ'),('h2_sigma',12.,'H2 ≤ 12σ')]
    for i,obj in enumerate(TARGETS):
        axis.text(-2.3,5.5-i,LABEL[obj],color=INK,weight='bold',va='center',size=10.5)
    for g,db in enumerate([70,80]):
        dx=g*4.35
        ok=sum(int(results[obj,db,'A']['joint4']) for obj in TARGETS)
        axis.text(dx+.02,7.55,f'{db} dB     /     {ok} of 6 clear all four',color=INK,va='center',weight='bold',size=12)
        for j,(key,cut,title) in enumerate(limits):
            x=dx+j
            axis.text(x+.50,6.52,title,va='center',ha='center',color=GRAY,size=9.5)
            for i,obj in enumerate(TARGETS):
                val=float(results[obj,db,'A'][key])
                good=(val>=cut if j==1 else val<=cut)
                y=5-i
                axis.add_patch(Rectangle((x+.018,y+.035),.964,.93,ec='none',fc='#ddf1ec' if good else '#fce4d9'))
                axis.text(x+.5,y+.5,format(val,'.3f' if j<2 else '.2f'),ha='center',va='center',size=11.6,
                          color='#076258' if good else '#98381d',weight='medium' if good else 'bold')
    fig.text(.053,.081,'WITHIN LIMIT',color=TEAL,weight='bold',size=10)
    fig.text(.184,.081,'OUTSIDE LIMIT',color='#98381d',weight='bold',size=10)
    fig.text(.344,.081,'Each held-out residual uses the complex RMS of the measured waves, in noise units.',color=GRAY,size=9.5)
    fig.text(.053,.036,'No 12³ block mask can reach 0.70 IoU on the four blocks or the crossed bars. Every 80 dB out-of-band prediction exceeds 12σ.',color=GRAY,size=9.8)
    save(fig,'thresholds')
if __name__=='__main__':chart(analyse())
