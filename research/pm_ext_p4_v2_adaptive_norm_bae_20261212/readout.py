"""Conditional on the fitted fields, exact distribution over new held-wave thermal noise."""
from score_images import *
from scipy.special import ndtr
def evaluate(out,n,t,key,v,k,x,y,arm,ref):
    for h in ('h1','h2'):
        def e(z,kind):
            a=z[h]-ref[h+'_'+kind]
            return (a if h=='h1' else upper_triangle(a)).ravel()/(np.sqrt(2)*float(ref[h+'_sigma_70']))
        a=e(x,'clean');b=e(y,'clean')
        c=b-a
        mean=sq(b)-sq(a);change=sq(e(y,'70'))-sq(e(x,'70'))
        sd=np.sqrt(2*sq(c)/len(c))
        self_energy=sq(c)
        cross=2*np.vdot(a,c).real/len(c)
        assert abs(mean-cross-self_energy)<2.e-8
        out.append(dict(n=n,target=t,key=key,view=v,k=k,contrast=arm,held=h,N=len(c),observed=change,
               mean=mean,step=self_energy,cross=cross,sd=sd,win_probability=ndtr(-mean/sd) if sd>0 else float(mean<0),
               better=int(change<0),changed_sign=int(np.sign(change)!=np.sign(mean)),identical=int(sd==0)))
def calculate(A):
    out=[]
    if A:
        for n in (12,16):
            for t in TARGETS:
                ref=vault(n,t)
                for v in METHOD:
                    key,p=raw(n,t,v)
                    def load1(s):return arrays(loc(key,'base',s))
                    mid,extra,repeat=map(load1,('mid','adapt','repeat'))
                    for x,y,a in [(p['x'],mid,'mid-v8'),(p['x'],extra,'adapt-v8'),(repeat,extra,'adapt-repeat')]:
                        evaluate(out,n,t,key,v,0,x,y,a,ref)
    else:
        for r in json.load((OUT/'codes/offline/labels.json').open()):
            if not int(r['k']):continue
            t=r['target'];k=int(r['k']);key='c%03d'%r['i'];ref=vault(12,t)
            for m in ('mid','adapt'):
                q=arrays(loc(key,'auto',m))
                for b in ('heat',m):
                    p=arrays(loc(key,'base',b))
                    evaluate(out,12,t,key,'coded',k,p,q,m+'-'+b,ref)
    prefix='A' if A else 'C'
    csvout(prefix+'_readout',out)
    rows=[]
    for arm in sorted(set(v['contrast'] for v in out)):
        for h in ('h1','h2'):
            xx=[v for v in out if v['contrast']==arm and v['held']==h]
            p=np.array([r['win_probability'] for r in xx if not r['identical']])
            rows.append(dict(contrast=arm,held=h,conditions=len(xx),identical=len(xx)-len(p),
                    observed_wins=sum(r['better'] for r in xx),flips=sum(r['changed_sign'] for r in xx),
                    above95=int((p>.95).sum()),below05=int((p<.05).sum()),unclear=int(((p>=.05)&(p<=.95)).sum())))
    csvout(prefix+'_readout_summary',rows)
if __name__=='__main__':
    for src in sys.argv[1:] or ['A','C']:calculate(src=='A')

