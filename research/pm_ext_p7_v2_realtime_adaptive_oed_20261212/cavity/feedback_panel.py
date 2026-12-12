"""Mechanism summary for the three post-unsealing interventions."""
from panels import *
def localization_series(work,out):
    values=[]
    for target in NAMES:
        reference=read(work/'vault'/(target+'.npz'))['x'].ravel()
        support=reference>=.30
        for snr in SNRS:
            for arm,path in [('serial',work),('p_serial',work/'ensemble')]:
                scan=read(path/'scans'/(key(target,snr,24,arm)+'.npz'))
                for i,mean in enumerate(scan['means']):
                    x=np.maximum(mean,0)
                    values.append(dict(target=target,snr=snr,arm=arm,k='24',observed=4*(i+1),
                                    initial_rel_l2=np.linalg.norm(x-reference)/np.linalg.norm(reference),
                                    roi_boost=x[support].sum()/max(x.sum(),1e-30)/support.mean()))
    save_csv(out/'ensemble/localization.csv',values)
def run(out):
    plans=old=rows(out/'ensemble/localization.csv')
    combined=rows(out/'ensemble/contrasts.csv')+rows(out/'contrasts.csv')
    large=rows(out/'expanded/contrasts.csv')
    fig=base('Better localization changed few codes',
             'Post-exposure checks    /    the same ten objects    /    24 codes and 12 seconds    /    two paired SNRs',(10.5,7.5))
    g=fig.add_gridspec(2,2,left=.11,right=.975,top=.828,bottom=.107,hspace=.49,wspace=.42,width_ratios=[1,1.07])
    for j,(metric,title0,yl) in enumerate((('initial_rel_l2','A   Online material error','Relative L₂'),
                                         ('roi_boost','B   Estimated mass in the true support','Mass / support fraction'))):
        ax=fig.add_subplot(g[0,j]);ax.set_title(title0,loc='left')
        for group,arm,c,a in ((old,'serial',GREEN,'Born'),(plans,'p_serial',PURPLE,'Particle')):
            x=[4,8,12,16,20]
            v=[np.percentile([f(r,metric) for r in group if r['arm']==arm and int(r['observed'])==n and r['k']=='24'],[25,50,75]) for n in x]
            lo,md,hi=np.asarray(v).T
            ax.plot(x,md,color=c,label=a,lw=1.8,marker='o',ms=4)
            ax.fill_between(x,lo,hi,color=c,alpha=.12)
        ax.set_xlabel('Observed codes');ax.set_xticks(x);ax.set_ylabel(yl)
        if j==1:ax.axhline(1,color=INK,ls=':',lw=.85)
        ax.legend(loc='upper left' if j==0 else 'upper right',ncol=2,fontsize=8)
        ticks(ax)
    ax=fig.add_subplot(g[1,0]);ax.set_title('C   Remaining codes shared with a fixed design',loc='left')
    spread=rows(out/'ensemble/overlap.csv')
    for j,(arm,c,txt) in enumerate((('serial',GREEN,'Born vs uniform'),('p_serial',PURPLE,'Particle vs prior'))):
        val=[f(r,'n_common_codes') for r in spread if r['arm']==arm]
        x=np.arange(1,11)
        mid=np.mean(np.asarray(val).reshape(10,2),axis=1)
        ax.scatter(x+.18*(j-.5),mid,s=27,marker='s' if j else 'o',color=c,label=txt)
    ax.set_xlim(.5,10.5);ax.set_xticks(range(1,11));ax.set_ylim(17.9,20.35);ax.set_yticks((18,18.5,19,19.5,20))
    ax.set_xlabel('Object ID');ax.set_ylabel('Shared codes out of 20')
    ax.legend(ncol=2,loc='lower left',columnspacing=.7,fontsize=8,handletextpad=.3);ticks(ax)
    ax=fig.add_subplot(g[1,1]);ax.set_title('D   Same-pool results versus empty D',loc='left')
    ax.axvline(1,color=INK,lw=1)
    names=['Uniform','Born serial','Particle prior','Particle serial','6,553 serial']
    for j,(metric,m,c,txt) in enumerate((('rel_l2_ratio','o',ORANGE,'L₂ error'),('local_snr_ratio','s',GREEN,'Amplitude SNR'))):
        y=np.arange(len(names))[::-1]
        values=[]
        for a,items in (('uniform',combined),('serial',combined),('p_static',combined),('p_serial',combined),('serial',large)):
            z=next(r for r in items if r['arm']==a and r['ref_arm']=='empty' and r['k']==r['ref_k']=='24')
            values.append(f(z,metric))
        ax.scatter(values,y,color=c,s=28,marker=m,label=txt)
        for h,v in zip(y,values):ax.text(v+.016,h,f'{v:.3f}',va='center',size=8.0,color=c)
    ax.set_yticks(y,names);ax.set_xlim(.98,1.633);ax.set_ylim(-1.25,4.55)
    ax.set_xlabel('Geometric mean ratio')
    ax.legend(ncol=2,loc='lower right',columnspacing=.7,handletextpad=.2,fontsize=8);ticks(ax)
    fig.text(.025,.025,'A–B show medians and interquartile ranges. C averages two SNRs per object. D uses 544 candidates except in the last row.',fontsize=8.9)
    save(fig,out/'feedback')
if __name__=='__main__':
    work=WORK if len(sys.argv)<2 else Path(sys.argv[1])
    out=HERE if len(sys.argv)<3 else Path(sys.argv[2])
    localization_series(work,out)
    run(out)
