"""E5 offline only. No optimization or new measurements.
Each code has its own resonant field. Keep the raw total S phase distinct
from the phase controlling the directional derivative of the objective.
"""
import os,sys,json,csv
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
from numpy.linalg import norm
from numpy.polynomial import chebyshev as C
ROOT=Path(__file__).resolve().parent
Q=ROOT.parent/'paper_b_observability_p0p1_validation_20261216'
A=Path(os.environ.get('AUDIT_OUT',ROOT.parents[1]/'.artifacts'/ROOT.name)).resolve()/'e5'
DATA=ROOT/'data'
FIG=ROOT/'figures'
sys.path.insert(0,str(Q/'src'/'tap_tcm_hardware_codesign_flagship_20261213'))
import hardware as h
from functools import lru_cache
PLAN=json.loads((Q/'locked/designs.json').read_text())
UP=np.triu_indices(4)
LAYOUTS=['G3','S2']
OBJECTS=['empty','target1','sphere']
NAMED={'G3':'G3','S2':'S2','target1':'Target 1','empty':'Empty','sphere':'Sphere'}
TONES=[2700,3000,3150,3500]
F0=3500.
COL=['#233e62','#ac412b','#147967']
def save(name,rows):
    assert rows
    keys=list(dict.fromkeys(key for r in rows for key in r))
    def fmt(x):
        if isinstance(x,(float,np.floating)) and not np.isfinite(x):return ''
        if isinstance(x,(np.bool_,bool)):return int(x)
        return x
    with (DATA/('E5_'+name+'.csv')).open('w',newline='') as file:
        writer=csv.DictWriter(file,keys,lineterminator='\n')
        writer.writeheader()
        writer.writerows([{k:fmt(v)for k,v in row.items()} for row in rows])
def angle(x,y):return abs(np.angle(x*np.conj(y),deg=True))
def unit(a,b):return np.vdot(a,b).real/norm(a)/norm(b)
def stats(a):
    a=np.asarray(a)
    return np.median(a),np.min(a),np.max(a)
def fullten(v):
    u=np.zeros(v.shape[:-1]+(4,4),complex)
    u[...,UP[0],UP[1]]=v;u[...,UP[1],UP[0]]=v
    return u
@lru_cache(None)
def readout(n):
    d=dict(np.load(A/(n+'.npz')))
    codes=[];weights=[];S=[];T=[]
    for freq,z,D in zip(d['mhz'],d['z'],d['D']):
        f=freq/1000
        row=PLAN[n]['plan'][str(f if f<3.4 else 3.5)]
        ld,ix=h.states(f,row['codes'],row['route'])
        assert np.all(np.array(row['route'])==0) and min(row['weights'])>=.035-1.e-10
        assert abs(np.sum(row['weights'])-20)<1.e-8
        blank,I=h.drive(z[0],ld,ix)
        S.append([h.upper(blank)]+[h.upper(h.drive(a,ld,ix)[0])for a in z[1:]])
        T.append([.5*h.upper(I.transpose(0,2,1)@v@I) for v in D])
        codes.append([''.join(map(str,c))for c in row['codes']])
        weights.append(row['weights'])
    S=np.asarray(S);T=np.asarray(T)
    assert S.shape==(104,3,20,10)
    assert np.array_equal(d['mhz'],TONES[:3]+list(range(3400,3601,2)))
    return {**d,'S':S,'T':T,'codes':codes,'w':np.array(weights)}
def directional(s0,s1,T,w):
    # All arrays are code x channel; w contains the dwell of each code.
    Y=s1-s0;phase=angle(s1,s0);theta=angle(Y,T)
    wd=np.sqrt(w[:,None])/h.SIG
    u=wd*Y;v=wd*T
    raw=(u*v.conj()).real
    linear=abs(u)*abs(v)
    imax=np.unravel_index(np.argmax(phase),phase.shape)
    assert np.allclose(raw,linear*np.cos(theta*np.pi/180),atol=1.e-9,rtol=2.e-12)
    return dict(
        S_phase_med_deg=np.median(phase),S_phase_max_deg=np.max(phase),S_over90=int((phase>90).sum()),
        S_max_channel='%d%d'%tuple(1+a[imax[1]] for a in UP),S_max_min_amp=min(abs(s1[imax]),abs(s0[imax])),
        S_phase_offdiag_med_deg=np.median(phase[:,UP[0]!=UP[1]]),
        S_phase_diag_med_deg=np.median(phase[:,UP[0]==UP[1]]),
        theta_med_deg=np.median(theta),theta_max_deg=np.max(theta),theta_over90=int((theta>90).sum()),
        phase_negative_weight_fraction=linear[raw<0].sum()/linear.sum(),
        pos_dot=raw[raw>0].sum(),neg_dot=raw[raw<0].sum(),dot=raw.sum(),
        wave_norm=norm(u),tangent_norm=norm(v),cosine=unit(v,u),
        code_cos_neg=int((raw.sum(1)<0).sum()),channels=phase.size)
def measure(n,i,bg):
    y=readout(n);f=y['mhz'][i];w=y['w'][i]
    s0=y['S'][i,0];s=y['S'][i,bg];T=y['T'][i,bg-1]
    key=dict(layout=n,load=OBJECTS[bg],MHz=f,schedule_MHz=f if f<3400 else 3500)
    summary=dict(key,**directional(s0,s,T,w))
    percode=[];channels=[]
    for c in range(len(w)):
        spec=dict(key,slot=c+1,code=y['codes'][i][c],dwell=w[c])
        q=directional(s0[c:c+1],s[c:c+1],T[c:c+1],w[c:c+1])
        percode.append(dict(spec,**q))
        for j,(a,b) in enumerate(zip(*UP)):
            first=s0[c,j];second=s[c,j];t=T[c,j];gap=second-first
            channels.append(dict(spec,local_1based=f'S{a+1}{b+1}',port_i_zero_based=h.ACTIVE[a],port_j_zero_based=h.ACTIVE[b],
                S0_real=first.real,S0_imag=first.imag,S1_real=second.real,S1_imag=second.imag,
                T_real=t.real,T_imag=t.imag,S_phase_deg=angle(second,first),theta_deg=angle(gap,t),
                dot=w[c]*(gap*np.conj(t)).real/(h.SIG**2)))
    assert abs(sum(r['dot'] for r in channels)-summary['dot'])<1e-6
    return summary,percode,channels

def approx(F,Y,degree,mask):
    """One complex denominator for 10 independent channels. Polynomial numerator
    of degree m+2. Fit normalized by one common factor, not by channel magnitudes.
    """
    scale=100.
    x=(np.asarray(F)-F0)/scale
    center=Y[mask].mean(axis=0)
    Yc=Y-center
    H=C.chebvander(x,degree+2)
    v=H[mask]
    q,u=np.linalg.qr(v)
    # Minimize ||Y*D-N|| under unit length of the denominator Chebyshev coefficients.
    m=Yc[mask,:,None]*v[:,None,:degree+1]
    w=m.reshape(len(v),-1)
    a=q.conj().T@w
    co=np.linalg.solve(u,a)
    residual=(w-q@a).reshape(-1,degree+1)
    den=np.linalg.svd(residual,full_matrices=False)[2][-1].conj()
    num=co.reshape(degree+3,10,degree+1)@den
    roots=C.chebroots(den)
    residues=C.chebval(roots,num).T/C.chebval(roots,C.chebder(den))[:,None]*scale
    yfit=(H@num)/C.chebval(x,den)[:,None]
    return F0+scale*roots,residues,norm(yfit[~mask]-Yc[~mask])/norm(Yc[~mask]) if not mask.all() else norm(yfit-Yc)/norm(Yc),yfit+center
def residue_overlap(a,b):
    # Frobenius norm on the complete reciprocal matrix.
    a,b=fullten(a),fullten(b)
    return abs(np.vdot(a,b))/(norm(a)*norm(b))
def fit(F,Y):
    m=np.ones(len(F),bool)
    p,R,fiterr,pred=approx(F,Y,10,m)
    p8,R8,loerr,_=approx(F,Y,8,m)
    po,Ro,holderr,_=approx(F,Y,10,np.arange(len(F))%2==0)
    rows=[]
    for j,(pole,r) in enumerate(zip(p,R)):
        f,g=pole.real,pole.imag
        if not F.min()<=f<=F.max():continue
        a=np.argmin(abs(p8-pole));b=np.argmin(abs(po-pole))
        drift=max(abs(p8[a]-pole),abs(po[b]-pole))
        sv=np.linalg.svd(fullten(r),compute_uv=False)
        # The fitted singular line has peak amplitude ||R||/gamma.
        amp=norm(r)/max(abs(g),1e-14)
        ok=bool(g>0 and f-g>=F.min() and f+g<=F.max() and amp>2e-3 and
                drift<=max(.01,.15*(2*g)) and holderr<.05 and sv[0]/norm(sv)>.90)
        rows.append(dict(pole=pole,r=r,pred=pred,
            f_MHz=f,gamma_MHz=g,width_MHz=2*g,Q=f/(2*g) if g>0 else np.nan,
            peak_residue=amp,strength_3500=norm(r)/abs(F0-pole),
            leading_singular_fraction=sv[0]/norm(sv),err_fit=fiterr,err_holdout=holderr,
            err_order8=loerr,stability_MHz=drift,supported=ok))
    return sorted(rows,key=lambda r:abs(r['f_MHz']-F0))
def raw_width(F,Y,row):
    """Subtract fitted background but retain the original samples for this check."""
    p=row['pole']
    residual=Y-row['pred']+row['r'][None,:]/(F[:,None]-p)
    power=(abs(residual)**2).sum(1)
    imax=np.argmax(power);peak=power[imax]
    def crossing(step):
        i=imax
        while 0<=i+step<len(F):
            if power[i+step]<=peak/2:
                return F[i]+(peak*.5-power[i])*(F[i+step]-F[i])/(power[i+step]-power[i])
            i+=step
        return np.nan
    left,right=crossing(-1),crossing(1)
    return dict(sample_peak_MHz=F[imax],sample_lo_MHz=left,sample_hi_MHz=right,sample_width_MHz=right-left),power
def best_pair(base,candidates):
    if base is None:return None,dict(reason='no_supported_empty')
    valid=[v for v in candidates if v['supported'] and abs(v['f_MHz']-base['f_MHz'])<=80]
    if not valid:return None,dict(reason='no_supported_nearby')
    pairs=sorted([(residue_overlap(base['r'],v['r']),k) for k,v in enumerate(valid)],reverse=True)
    overlap,j=pairs[0]
    gap=overlap-(pairs[1][0] if len(pairs)>1 else 0.)
    detail=dict(candidates=len(valid),best_overlap=overlap,margin=gap)
    if overlap<.7 or gap<.1:
        return None,dict(detail,reason='weak_overlap' if overlap<.7 else 'ambiguous_match')
    return dict(valid[j],overlap=overlap,overlap_margin=gap),dict(detail,reason='accepted')


def scalar_fields(row):
    return {k:v for k,v in row.items() if k not in ('pole','r','pred','power')}
def poles(n):
    data=readout(n)
    ix=data['mhz']>=3400
    F=data['mhz'][ix];S=data['S'][ix];T=data['T'][ix]
    ref=np.argmin(abs(F-F0))
    full=[];pairs=[];trace=[];display={}
    for c in range(20):
        info=dict(layout=n,slot=c+1,code=data['codes'][-1][c],dwell=data['w'][-1,c])
        modes=[]
        for j in range(3):
            candidates=fit(F,S[:,j,c])
            for k,r in enumerate(candidates):
                r['order_by_distance']=k+1
                level,curve=raw_width(F,S[:,j,c],r)
                r.update(level,power=curve)
                full.append(dict(info,load=OBJECTS[j],**scalar_fields(r)))
            modes.append(candidates)
        empty=next((v for v in modes[0] if v['supported']),None)
        for j in [1,2]:
            y=S[ref,j,c]-S[ref,0,c];u=T[ref,j-1,c];cosine=unit(y,u)
            match,detail=best_pair(empty,modes[j])
            row=dict(info,**detail,load=OBJECTS[j],paired=int(match is not None),cosine=cosine,
                dot=np.vdot(y,u).real*info['dwell']/h.SIG**2)
            if empty:row.update({'empty_'+k:v for k,v in scalar_fields(empty).items()})
            if match:
                p0,p1=empty['pole'],match['pole']
                f0,f1=p0.real,p1.real
                a,b=p0.imag,p1.imag
                ratio=(F0-p0)/(F0-p1)
                predicted=(F0-f0)*(F0-f1)+a*b
                assert np.sign(predicted)==np.sign(ratio.real)
                yp=empty['r']*(p1-p0)/((F0-p0)*(F0-p1))
                ypw=match['r']/(F0-p1)-empty['r']/(F0-p0)
                def projection(wave):return np.vdot(u,wave).real*info['dwell']/h.SIG**2
                assert abs(row['dot']-projection(ypw)-projection(y-ypw))<1e-6
                row.update({'loaded_'+k:v for k,v in scalar_fields(match).items()})
                drift=empty['stability_MHz']+match['stability_MHz']
                row.update(shift_MHz=f1-f0,shift_over_width0=abs(f1-f0)/(2*a),
                    fit_drift_sum_MHz=drift,shift_exceeds_drift=abs(f1-f0)>drift,
                    shift_over_width1=abs(f1-f0)/(2*b),crosses_3500=(F0-f0)*(F0-f1)<0,
                    proxy_MHz2=predicted,proxy_deg=abs(np.angle(ratio,deg=True)),
                    proxy_cos=ratio.real/abs(ratio),
                    proxy_same_sign=np.sign(cosine)==np.sign(ratio.real),
                    constant_residue_wave_error=norm(y-yp)/norm(y),
                    actual_residue_wave_error=norm(y-ypw)/norm(y),
                    local_proxy_wave_error=norm(y-u*ratio)/norm(y),
                    fitted_mode_dot=projection(ypw),rest_dot=projection(y-ypw),
                    constant_residue_mode_dot=projection(yp),
                    sampled_width0_valid=np.isfinite(empty['sample_width_MHz']),
                    sampled_width1_valid=np.isfinite(match['sample_width_MHz']))
                display[c,j]=(empty,match)
                for k,f in enumerate(F):
                    trace.append(dict(info,load=OBJECTS[j],MHz=f,
                        P0_isolated=empty['power'][k],P1_isolated=match['power'][k],
                        P0_lorentz=norm(empty['r'])**2/abs(f-p0)**2,
                        P1_lorentz=norm(match['r'])**2/abs(f-p1)**2))
            pairs.append(row)
    return full,pairs,trace,display

def pole_summary(pairs):
    out=[]
    for n in LAYOUTS:
        for bg in OBJECTS[1:]:
            rows=[r for r in pairs if r['layout']==n and r['load']==bg and r['paired']]
            entry=dict(layout=n,load=bg,valid_pairs=len(rows),total_pairs=20)
            if rows:
                for k in ('empty_f_MHz','loaded_f_MHz','empty_width_MHz','loaded_width_MHz',
                        'empty_Q','loaded_Q','shift_MHz','shift_over_width0','shift_over_width1',
                        'proxy_deg','empty_err_holdout','loaded_err_holdout','loaded_overlap',
                        'loaded_stability_MHz','empty_stability_MHz','constant_residue_wave_error',
                        'actual_residue_wave_error','local_proxy_wave_error','empty_sample_width_MHz',
                        'loaded_sample_width_MHz'):
                    v=[r[k] for r in rows if np.isfinite(r[k])]
                    if v:
                        for name,val in zip(('med','min','max'),stats(v)):entry[k+'_'+name]=val
                for k in ['crosses_3500','proxy_same_sign','sampled_width0_valid','sampled_width1_valid','shift_exceeds_drift']:
                    entry[k+'_count']=sum(r[k] for r in rows)
                for k in ['dwell','dot','fitted_mode_dot','rest_dot','constant_residue_mode_dot']:
                    entry['paired_'+k]=sum(r[k] for r in rows)
                entry['unmatched_dot']=sum(r['dot']for r in pairs if r['layout']==n and r['load']==bg and not r['paired'])
                entry.update(shift_gt_width_count=sum(r['shift_over_width1']>1 for r in rows),
                    observed_negative=sum(r['cosine']<0 for r in rows),proxy_negative=sum(r['proxy_cos']<0 for r in rows),
                    four_or_more_steps_empty=sum(r['empty_width_MHz']>=8 for r in rows),
                    four_or_more_steps_loaded=sum(r['loaded_width_MHz']>=8 for r in rows))
            out.append(entry)
    return out

def collect():
    tones=[];channels=[];percode=[];frequency=[];direct=[];computing=[];pairs=[];allmodes=[];traces=[];display={}
    with (Q/'data/frequency_directions.csv').open() as f:
        ref={round(float(r['GHz'])*1000):r for r in csv.DictReader(f)
          if r['layout']=='G3'and r['target']=='1'and r['mode']=='single'}
    for n in LAYOUTS:
        y=readout(n);audit=[]
        for raw in y['direct']:
            names=('MHz','bare_Z_rel','bare_F_rel','Z0_rel','ZT_rel','ZB_rel','tangents_rel','direct_residual','direct_recip')
            direct.append(dict(layout=n,**dict(zip(names,raw))))
        for i,f in enumerate(y['mhz']):
            for bg in (1,2):
                if f in TONES:
                    spec,code,ch=measure(n,i,bg)
                    percode+=code;channels+=ch
                    if n=='G3' and bg==1:
                        for k in ('cosine','dot','wave_norm','tangent_norm'):
                            old=float(ref[f][k])
                            spec[k+'_history']=old
                            np.testing.assert_allclose(spec[k],old,rtol=1e-6,atol=1e-8)
                            audit.append(abs(spec[k]-old)/abs(old))
                    tones.append(spec)
                if f>=3400:
                    frequency.append(dict(layout=n,load=OBJECTS[bg],MHz=f,
                        **directional(y['S'][i,0],y['S'][i,bg],y['T'][i,bg-1],y['w'][i])))
        computing.append(dict(layout=n,**json.loads(str(y['meta'])),max_residual=max(y['err']),
            max_reciprocity=max(y['sym']),archived_empty=max(y['old'][:,1]),
            archived_target=max(y['old'][:,2]),archived_directions=max(audit) if audit else ''))
        assignments,matched,trace,pics=poles(n)
        pairs+=matched;allmodes+=assignments;traces+=trace;display[n]=pics
    ps=pole_summary(pairs)
    prefix=[]
    for n in LAYOUTS:
        for bg in OBJECTS[1:]:
            rows=sorted([r for r in tones if r['layout']==n and r['load']==bg],key=lambda r:r['MHz'])
            for i,row in enumerate(rows):
                block=rows[:i+1]
                num=sum(r['dot']for r in block)
                ynorm=np.sqrt(sum(r['wave_norm']**2 for r in block))
                tnorm=np.sqrt(sum(r['tangent_norm']**2 for r in block))
                prefix.append(dict(layout=n,load=bg,through_MHz=row['MHz'],cosine=num/ynorm/tnorm,
                                   dot=num,wave_norm=ynorm,tangent_norm=tnorm))
    save('prefix',prefix)
    # Keep the fitted residues per channel at the working frequency so that
    # the signed decomposition can be checked without rerunning a field solve.
    modal=[]
    for v in channels:
        if v['MHz']!=3500:continue
        n=v['layout'];key=(v['slot']-1,OBJECTS.index(v['load']))
        if key not in display[n]:continue
        a,b=display[n][key]
        j=[f'S{i+1}{k+1}' for i,k in zip(*UP)].index(v['local_1based'])
        ra,rb=a['r'][j],b['r'][j];p0,p1=a['pole'],b['pole']
        term=rb/(3500-p1)-ra/(3500-p0)
        tangent=complex(v['T_real'],v['T_imag'])
        signed=v['dwell']*(term*tangent.conjugate()).real/h.SIG**2
        modal.append(dict({k:v[k] for k in ('layout','load','slot','code','local_1based','dwell','dot')},
            residue0_real_MHz=ra.real,residue0_imag_MHz=ra.imag,
            residue1_real_MHz=rb.real,residue1_imag_MHz=rb.imag,
            fitted_mode_dot=signed,rest_dot=v['dot']-signed))
    for v in pairs:
        if v['paired']:
            chk=[z for z in modal if all(z[k]==v[k] for k in ('layout','load','slot'))]
            assert len(chk)==10 and abs(sum(z['fitted_mode_dot'] for z in chk)-v['fitted_mode_dot'])<1e-6
    if modal:save('mode_channels',modal)
    # The main artifact is a four-frequency table with matched sweep summaries only
    # at 3.5 GHz. Other tones do not reuse the 3.5-GHz code table.
    for row in tones:
        if row['MHz']==3500:
            summary=next(r for r in ps if r['layout']==row['layout'] and r['load']==row['load'])
            lost=sum(v['dot'] for v in pairs if v['layout']==row['layout'] and v['load']==row['load'] and not v['paired'])
            assert abs(row['dot']-summary.get('paired_dot',0)-lost)<1e-6
            row.update(summary)
    # Twenty-code median and maximum for each physical channel separately.
    phase_ab=[]
    for r in tones:
        fields=('layout','load','MHz')
        sel=[x for x in channels if all(x[k]==r[k] for k in fields)]
        for i,j in zip(*UP):
            rows=[x for x in sel if x['local_1based']==f'S{i+1}{j+1}']
            assert len(rows)==20
            line={k:rows[0][k] for k in (*fields,'local_1based','port_i_zero_based','port_j_zero_based')}
            for k in ('S_phase_deg','theta_deg'):
                v=np.array([x[k] for x in rows])
                line.update({k+'_med':np.median(v),k+'_max':v.max(),k+'_over90':int((v>90).sum())})
            line['dot']=sum(x['dot'] for x in rows)
            phase_ab.append(line)
    save('phase_by_ab',phase_ab)
    save('g3_resonance_phase',tones);save('phase_per_code',percode);save('phase_channels',channels)
    save('sweep',frequency);save('timing',computing);save('assembly_check',direct)
    save('poles',allmodes);save('pairing',pairs);save('pole_summary',ps)
    if traces:save('isolated_samples',traces)
    return tones,frequency,channels,pairs,display


def figures(tones,frequency,channels,pairs,display):
    os.environ.setdefault('MPLCONFIGDIR',str(A/'mpl'))
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'axes.titlesize':9.3,
        'axes.titleweight':'bold','xtick.labelsize':7.6,'ytick.labelsize':7.6,'axes.spines.top':False,
        'axes.spines.right':False,'axes.linewidth':.62,'axes.edgecolor':'#788796','xtick.color':'#304856',
        'ytick.color':'#304856','text.color':'#142e43','axes.labelcolor':'#142e43',
        'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False,'legend.fontsize':7.6,
        'xtick.major.size':3,'ytick.major.size':3,'lines.linewidth':1.28})
    def done(f,stem):
        FIG.mkdir(exist_ok=True,parents=True)
        f.savefig(FIG/(stem+'.pdf'),metadata={'CreationDate':None,'ModDate':None},bbox_inches='tight',pad_inches=.045)
        f.savefig(FIG/(stem+'.svg'),bbox_inches='tight',pad_inches=.045)
        if '--preview' in sys.argv:f.savefig(A/(stem+'.png'),dpi=160,bbox_inches='tight',pad_inches=.06)
        plt.close(f)
    fig,ax=plt.subplots(2,2,figsize=(7.1,4.94))
    fig.subplots_adjust(left=.102,right=.974,top=.89,bottom=.10,hspace=.54,wspace=.32)
    legends=[Line2D([],[],c=c,label=NAMED[key]) for c,key in zip(COL,OBJECTS)]
    legends.append(Line2D([],[],c='#43505d',ls=':',lw=.9,label='3.50 GHz'))
    fig.legend(handles=legends,ncol=4,loc='upper center',bbox_to_anchor=(.52,1.004),handlelength=1.9,columnspacing=2)
    for k,n in enumerate(LAYOUTS):
        b=ax[0,k]
        rolls=display[n]
        candidates=[j for j in range(20) if (j,1) in rolls and (j,2) in rolls]
        candidates=candidates or [j for j in range(20) if (j,1) in rolls]
        if candidates:
            slot=max(candidates,key=lambda r:readout(n)['w'][-1,r])
            fields=[*rolls[slot,1]]
            if (slot,2) in rolls:fields.append(rolls[slot,2][1])
            xmin=max(3400,min([3500]+[r['f_MHz']-max(2*r['width_MHz'],5.) for r in fields]))
            xmax=min(3600,max([3500]+[r['f_MHz']+max(2*r['width_MHz'],5.) for r in fields]))
            f=np.linspace(xmin,xmax,2400)
            b.hlines(-10*np.log10(2),xmin,xmax,lw=.65,ls='--',color='#72828f')
            for j,r in enumerate(fields):
                p=r['pole']
                b.plot(f,-10*np.log10(1+((f-p.real)/p.imag)**2),color=COL[j],ls=['-','-','--'][j])
                y=10*np.log10(r['power']/r['peak_residue']**2)
                b.plot(np.arange(3400,3601,2),y,marker=['o','s','^'][j],ls='none',mfc='white',
                       mec=COL[j],ms=2.4,mew=.62)
            b.set(xlim=(xmin,xmax),ylim=(-18,.7),yticks=[-18,-12,-6,-3,0],xlabel='Frequency (MHz)')
            b.xaxis.set_major_locator(MaxNLocator(5,integer=True));b.ticklabel_format(useOffset=False,style='plain',axis='x')
            title=n+'   /   slot '+str(slot+1)
            if k==0:b.set_ylabel('Isolated power (dB)')
        else:
            b.text(.5,.6,n+'   /   no matched pole',transform=b.transAxes,ha='center')
            b.set(xlim=(3400,3600),xlabel='Frequency (MHz)')
            title=n
        b.axvline(3500,lw=.96,c='#43505d',ls=':')
        b.set_title(('(a)  ' if not k else '(b)  ')+title,loc='left',pad=7)
    cmap={'G3':COL[1],'S2':COL[0]}
    b=ax[1,0]
    b.axhline(0,color='#8795a1',lw=.75)
    b.axvline(3500,lw=.96,c='#43505d',ls=':')
    for n in LAYOUTS:
        r=[v for v in frequency if v['layout']==n and v['load']=='target1']
        b.plot([v['MHz'] for v in r],[v['cosine']for v in r],c=cmap[n],label=n)
        z=next(v['cosine']for v in r if v['MHz']==3500)
        b.plot(3500,z,marker='o',c=cmap[n],ms=4,markeredgewidth=.5,markeredgecolor='white')
    b.set(xlim=(3400,3600),ylim=(-1.06,1.06),xticks=np.arange(3400,3601,50),yticks=[-1,-.5,0,.5,1],
        xlabel='Frequency (MHz)',ylabel='Directional cosine')
    b.set_title('(c)  Target 1  /  20-code direction',loc='left',pad=7)
    b.legend(loc='lower left',ncol=2,handlelength=1.6,columnspacing=1.2)
    b=ax[1,1]
    bins=np.arange(0.,181.,15.)
    for j,n in enumerate(LAYOUTS):
        r=[v for v in channels if v['layout']==n and v['load']=='target1' and v['MHz']==3500]
        x=np.array([v['theta_deg'] for v in r])
        q=np.array([v['dwell']*abs(complex(v['T_real'],v['T_imag']))*
            abs(complex(v['S1_real']-v['S0_real'],v['S1_imag']-v['S0_imag'])) for v in r])
        frac=np.histogram(x,bins,weights=q/q.sum())[0]
        b.bar(bins[:-1]+4.1+6.8*j,frac,width=6.3,color=cmap[n],label=n)
    b.axvline(90,lw=.8,c='#647984',ls='--')
    b.set(xlim=(-1,181),xticks=np.arange(0,181,45),xlabel='Change vs. tangent (degrees)',ylabel='Weight fraction')
    b.set_title('(d)  Target 1  /  3.50 GHz',loc='left',pad=7)
    b.legend(loc='upper center',ncol=2,handlelength=1.25,columnspacing=1.0,
             frameon=True,framealpha=1,edgecolor='white',borderpad=.16)
    done(fig,'E5_g3_phase_flip')

    # Every active command is retained here, including unsuccessful matches.
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.4),sharey=True)
    fig.subplots_adjust(left=.095,right=.975,top=.875,bottom=.115,wspace=.16)
    reflegend=[]
    for j,obj in enumerate(OBJECTS):
        reflegend.append(Line2D([],[],ls='none',marker=['o','s','^'][j],c=COL[j],ms=4,label=NAMED[obj]))
    reflegend.append(Line2D([],[],lw=2.1,c='#76828e',alpha=.77,label='Half-power interval'))
    fig.legend(handles=reflegend,ncol=4,loc='upper center',bbox_to_anchor=(.50,1.003),handlelength=1.6,columnspacing=1.9)
    for k,(b,n) in enumerate(zip(axes,LAYOUTS)):
        b.axvline(3500,lw=.96,color='#43505d',ls=':')
        for c in range(1,21):
            selected=[row for row in pairs if row['layout']==n and row['slot']==c]
            assert len(selected)==2 and selected[0]['load']=='target1'
            if c%2==0:b.axhspan(c-.5,c+.5,color='#f3f6f8',zorder=-1)
            for j,(r,base) in enumerate(zip([selected[0],*selected],['empty','loaded','loaded'])):
                if base+'_f_MHz' not in r:continue
                f=r[base+'_f_MHz'];h=r[base+'_gamma_MHz']
                y=c+.255*(j-1)
                b.hlines(y,f-h,f+h,color=COL[j],lw=2.1,alpha=.53)
                b.plot(f,y,marker=['o','s','^'][j],ls='none',c=COL[j],ms=3.15,mec='white',mew=.34)
        b.set(xlim=(3400,3600),xticks=np.arange(3400,3601,50),ylim=(20.7,.3),
              yticks=np.arange(1,21),xlabel='Frequency (MHz)')
        b.set_title('('+('a' if not k else 'b')+')  '+n,loc='left',pad=5)
    axes[0].set_ylabel('Schedule slot')
    done(fig,'E5_all_slots')

def main():
    DATA.mkdir(exist_ok=True,parents=True)
    results=collect()
    figures(*results)
    print('E5',len(results[0]),'frequency rows,',len(results[3]),'paired code rows')
if __name__=='__main__':main()

