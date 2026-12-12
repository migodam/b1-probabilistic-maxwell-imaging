"""Offline falsification diagnostics. No returned parameter is consumed by inference."""
from pathlib import Path
import numpy as np
import argparse,csv,json
from figures import (EVIDENCE,HERE,ART,SRC,ROOT,read,plt,save,heading,cm,INK,
                     MUTED,mc,ScalarMappable,validate,resultpath)
from evaluate import write_csv,upper_triangle
def norm(a):
    return np.linalg.norm(a.ravel())
def tp():
    p=ART/'fresnel'
    assert (p/'all_sealed.json').is_file()
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(10.3,8.3))
    fig.subplots_adjust(left=.09,right=.88,top=.787,bottom=.076,wspace=.2,hspace=.44)
    heading(fig,'05   /   INSTITUT FRESNEL','Unseen cross-polarized fields',
            '7.50–8.00 GHz   /   6,561 complex pairs per target   /   Same scale within each target   /   No gain correction')
    for i,name in enumerate(['TwoCubes','CubeSpheres']):
        source=np.loadtxt(ROOT/'.artifacts/port_maxwell_gpu_fresnel_20261207/raw'/(name+'_TP.exp'))
        m=source[np.isin(source[:,3],[7.5,7.75,8.])]
        y=m[:,8]+1j*m[:,9]
        assert len(y)==6561
        scale=np.sqrt(np.mean(abs(y)**2))
        for j,arm in enumerate(['DBIM','B']):
            r,=[z for z in read(HERE/'fresnel/summary.csv') if z['target']==name and z['arm']==arm and z['selection']=='primary']
            base=p/['target-01','target-03'][i]/arm
            step=int(r['step'])
            assert json.loads((base/'fit.json').read_text())['accepted'][-1]['step']==step
            with np.load(base/f'held{step:02d}.npz') as z:
                pred={tuple(k):v for k,v in zip(z['keys'],z['waveform'])}
            x=np.array([pred[(round(t[3]*1000),round(t[0])%360,round(t[1]),round(t[2])%360,1)] for t in m])
            pieces=np.zeros_like(x)
            for f in [7.5,7.75,8.,'pooled']:
                idx=(m[:,3]==float(f)) if f!='pooled' else np.ones(len(m),bool)
                a,b=x[idx],y[idx]
                g=np.vdot(a,b)/np.vdot(a,a)
                e=norm(a-b)/norm(b)
                minimum=norm(a*g-b)/norm(b)
                gap=abs(e**2-minimum**2-(abs(1-g)*norm(a)/norm(b))**2)
                assert gap<1e-12
                if f!='pooled':pieces[idx]=g*a
                else:assert abs(e-float(r['out_tp']))<1e-10
                rows.append(dict(target=name,arm=arm,frequency=f,n=len(a),raw=e,gain_real=g.real,
                                 gain_imag=g.imag,min_scalar_error=minimum,identity_gap=gap,
                                 per_frequency_oracle=norm(pieces-y)/norm(y) if f=='pooled' else ''))
            # Density plot only. No raw observations are redistributed.
            def components(u):
                return np.r_[u.real,u.imag]/scale
            ref,fit=components(y),components(x)
            limit=3.5
            mask=(abs(ref)<=limit)&(abs(fit)<=limit)
            rows[-1]['shown_components']=int(mask.sum())
            a=axes[i,j]
            bins=np.linspace(-limit,limit,76)
            count=np.histogram2d(ref,fit,bins=(bins,bins))[0]
            assert int(count.sum())==int(mask.sum())
            rows[-1]['negative_measured']=int((ref<0).sum())
            rows[-1]['negative_predicted']=int((fit<0).sum())
            a.imshow(np.ma.masked_less(count.T,1),interpolation='nearest',origin='lower',
                     extent=(-limit,limit,-limit,limit),cmap=cm,norm=mc.LogNorm(vmin=1,vmax=200))
            a.plot([-limit,limit],[-limit,limit],ls='--',color='#B44835',lw=1.1)
            a.set(xlim=(-limit,limit),ylim=(-limit,limit),xticks=range(-3,4),yticks=range(-3,4))
            a.set_aspect('equal')
            a.set_title(f"{name}   /   {['DBIM–LM','B   PnP'][j]}   ·   {100*e:.1f}%",fontsize=10.5,pad=8)
            if not j:a.set_ylabel('Predicted  /  RMS')
            if i==1:a.set_xlabel('Measured  /  RMS')
            a.tick_params(labelsize=8)
    bar=fig.colorbar(ScalarMappable(norm=mc.LogNorm(vmin=1,vmax=200),cmap=cm),cax=fig.add_axes([.9,.245,.016,.4]))
    bar.set_label('Real + imaginary components per bin',labelpad=9,color=INK,fontsize=9)
    bar.set_ticks([1,3,10,30,100,200],labels=['1','3','10','30','100','200'])
    fig.text(.057,.014,'Axes clipped at ±3.5 times measured complex RMS. The error uses every channel. The dashed line marks exact prediction.',fontsize=8.5,color=MUTED)
    write_csv('tp_projection.csv',rows)
    save(fig,'tp_projection',250)
    for r in rows:
        if r['frequency']=='pooled':
            print(r['target'],r['arm'],*[round(r[k],6) for k in ['raw','min_scalar_error','per_frequency_oracle','shown_components']])
def sim():
    validate()
    out=[]
    for r in read(EVIDENCE/'scores.csv'):
        name,s,a,b=(r[k] for k in ('target','snr','arm','budget'))
        with np.load(SRC/'vault'/(name+'.npz')) as z,np.load(resultpath(name,int(s),a)) as pred:
            ref=z['x_fine']
            proj=z['x_projected']
            def extend(x):return np.kron(x,np.ones((2,2,2)))
            frac=norm(extend(proj)-ref)**2/norm(ref)**2
            gap=abs(float(r['fine_rel_l2'])**2-frac-(1-frac)*float(r['rel_l2'])**2)
            assert gap<1e-12
            for g in ['h1','h2']:
                def vec(x):return (upper_triangle(x) if g=='h2' else x).ravel()
                yy=vec(z[g+'_'+s])
                truth=vec(z[g+'_clean'])
                x=vec(pred[b+'_'+g])
                unit=float(z[g+'_sigma_'+s])*np.sqrt(2*len(x))
                dx=(x-truth)/unit
                dn=(yy-truth)/unit
                signal,noise,measured=norm(dx),norm(dn),norm(dx-dn)
                cross=2*np.vdot(dx,dn).real
                assert abs(measured-float(r[g+'_sigma']))<1e-8
                assert abs((measured**2-signal**2-noise**2+cross)/(1+signal**2))<1e-10
                out.append(dict(target=name,snr=s,arm=a,budget=b,group=g,grid_material_floor=np.sqrt(frac),
                    projection_identity_gap=gap,clean_sigma=signal,noise_sigma=noise,signed_cross_term=-cross,
                    measured_sigma=measured,min_same_noise_energy=abs(signal-noise),
                    guaranteed_miss=int(abs(signal-noise)>float(r[g+'_limit']))))
    assert len(out)==240
    write_csv('error_decomposition.csv',out)
    print('robust violations',sum(r['guaranteed_miss'] for r in out),'of',len(out))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('parts',nargs='+',choices=['real','sim'])
    args=parser.parse_args()
    if 'real' in args.parts:tp()
    if 'sim' in args.parts:sim()
