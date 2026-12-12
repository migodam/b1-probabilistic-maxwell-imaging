"""After scoring, attribute the change in withheld squared complex residual, without refitting."""
from close_panel import *
from offline import getcsv,rotate_z
import time
def pair(u,b,meas,clean,sig):
    scale=np.sqrt(2.*u.size)*sig
    d=(u-b).ravel()/scale
    orig=(b-clean).ravel()/scale
    noise=(meas-clean).ravel()/scale
    v=lambda x,y:float(np.vdot(x,y).real)
    sq=lambda x:v(x,x)
    length=sq(d)
    cross=2.*v(d,orig)
    sample=-2.*v(d,noise)
    delta=sq(orig-noise+d)-sq(orig-noise)
    clean_change=sq(orig+d)-sq(orig)
    err=abs(delta-(length+cross+sample))
    assert err<2.e-10*max(1.,abs(delta))
    return dict(displacement=length,interaction=cross,noise=sample,squared_difference=delta,clean_difference=clean_change,
       closure=err,helps=int(delta<0),helps_clean=int(clean_change<0),angle_negative=int(cross<0),
       sign_change=int(delta*clean_change<0))
def cavity(f,t):
    axis=(np.arange(24)+.5-12)*1.25/24
    u=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),axis=-1)
    box=(abs(rotate_z(u-[-.013,.021,-.017],.17))<[.245,.240,.263]).all(axis=-1)
    out={}
    for k,mask in [('box',box),('air',box&(t==0)),('negative',box&(t<.30))]:
        out[k+'_count']=int(mask.sum())
        out[k+'_positive']=int(((f>=.30)&mask).sum())
        out[k+'_rate']=float((f[mask]>=.30).mean())
        out[k+'_mean']=float(f[mask].mean())
    return out

def main():
    batch,lock=verify()
    rows=getcsv(E4/'scores.csv')
    source={(r['target'],r['snr'],r['arm'],r['stage']):r for r in rows}
    onset,clock=time.perf_counter(),time.process_time()
    details=[];air=[]
    for ids,p in batch:
        g=ids['group'];n=ids['target'];s=ids['snr']
        if ids['arm']!='A' or g=='stress':continue
        file={'old':SRC,'new':J/'confirmation','offset':J/'offset_panel'}[g]/'vault'/(n+'.npz')
        c=p.parent/(p.stem[:-1]+'C.npz')
        with np.load(p) as x,np.load(file) as vault,np.load(c) as y:
            opts=[('A','base'),('A','I'),('A','S'),('A','L'),('C','U')]
            if n=='hollow_cube':
                for a,k in opts+[('A','U')]:
                    sample=cavity((x if a=='A' else y)[k+'_material'],vault['x_fine'])
                    assert abs(float(source[n,str(s),a,k]['void_fill'])-sample['box_rate'])<1e-11
                    air.append(dict(target=n,snr=s,arm=a,stage=k,**sample))
                with np.load(SRC/'predictions'/f'{n}_{s}_pm_one_stage.npz') as pm:
                    z=pm['x'][1]
                    if len(z)==12:z=np.kron(z,np.ones((2,2,2)))
                    air.append(dict(target=n,snr=s,arm='PM',stage='full',**cavity(z,vault['x_fine'])))
            for wave in ('h1','h2'):
                select=take_upper if wave=='h2' else lambda q:q
                u,m,t=map(select,(x['U_'+wave],vault[wave+'_'+str(s)],vault[wave+'_clean']))
                scale=float(vault[wave+'_sigma_'+str(s)])
                for a,k in opts:
                    prev=select((x if a=='A' else y)[k+'_'+wave])
                    q=pair(u,prev,m,t,scale)
                    get=lambda arm,tag:float(source[n,str(s),arm,tag][wave+'_sigma'])
                    assert abs((get('A','U')**2-get(a,k)**2)-q['squared_difference'])<1.e-8
                    details.append(dict(group=g,target=n,snr=s,baseline=a+'_'+k,wave=wave,**q))
        nap=(time.process_time()-clock)/.25-(time.perf_counter()-onset)
        if nap>.02:time.sleep(nap)
    out=[]
    for g,k,h in sorted(set((r['group'],r['baseline'],r['wave']) for r in details)):
        sub=[r for r in details if (r['group'],r['baseline'],r['wave'])==(g,k,h)]
        assert len(sub)==12 and len({r['target'] for r in sub})==6
        out.append(dict(group=g,baseline=k,wave=h,n=6,conditions=12,
          **{l:float(np.mean([r[l] for r in sub])) for l in ['displacement','interaction','noise','squared_difference','clean_difference']},
          **{l:sum(r[l] for r in sub) for l in ['helps','helps_clean','angle_negative','sign_change']}))
    write_csv(E4/'complex_residual.csv',details)
    write_csv(E4/'complex_summary.csv',out)
    write_csv(E4/'cavity_region.csv',air)
    print('squared-error closures',len(details),max(d['closure'] for d in details),'cavity evaluations',len(air))
if __name__=='__main__':main()
