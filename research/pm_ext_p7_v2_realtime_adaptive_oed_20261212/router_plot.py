"""Independent reproduction of the analytic sector certificate, with all SNR conditions."""
from plotstyle import *
from study import write_json
from router import G,R,L,design,OUT
def figure():
    rows=read(OUT/'summary.csv')
    table={(r['rho'],r['k'],r['arm']):r for r in rows}
    levels=np.array(sorted(set(x['rho'] for x in rows)))
    d=G*R
    mu0=2/16/(1+d/2)**4
    tail=2+14*(15/16)**4/(1+d/16)**4
    cap=24/15/(1-d*d)**2
    q0=1-8*np.exp(-400/(128*(1+d/2)**2))
    ratio=np.sqrt((mu0+tail*q0*.96)/cap)
    assert ratio>2 and max(r['decision_ms_max'] for r in rows if r['k']==24)<64
    write_json(OUT/'certificate.json',dict(exploration=mu0,successful_focus=tail,
        q_lower=q0,static_cap=cap,eta=.96,snr_lower=ratio,qcrit=(4*cap-mu0)/(.96*tail)))
    fig,axes=plt.subplots(2,2,figsize=(10.3,6.6),gridspec_kw={'wspace':.35,'hspace':.43})
    fig.subplots_adjust(top=.93,bottom=.14,right=.98,left=.08)
    ax=axes[0,0]
    title(ax,'a','Probe signatures of the 15 possible sectors')
    g,mu,c,f=design()
    cell=np.vstack([c[:8],c[f[5]]])/G**2
    cmap=LinearSegmentedColormap.from_list('masked',['#f3f5f4','#9ccfc7','#0b746d','#052936'])
    im=ax.imshow(np.sqrt(cell),aspect='auto',cmap=cmap,vmin=0,vmax=1,interpolation='none')
    ax.set_yticks([1.5,5.5,15.5],['Rows','Columns','Focus'])
    ax.set_xticks([0,2,5,8,11,14],[1,3,6,9,12,15]);ax.set_xlabel('Sector index  ·  focus example at 6')
    ax.tick_params(length=0)
    for y in [3.5,7.5]:ax.axhline(y,color='white',lw=1.5)
    cb=fig.colorbar(im,ax=ax,pad=.025,aspect=25,fraction=.045,ticks=[0,.5,1])
    cb.set_label(r'Coupling  $|w_j|/\gamma$')
    ax=axes[0,1]
    title(ax,'b','Guaranteed gain over every static schedule')
    xx,yy=np.meshgrid(np.linspace(0,1,251),np.linspace(.4,1,201))
    gain=np.sqrt((mu0+tail*xx*yy)/cap)
    im=ax.imshow(gain,origin='lower',extent=(0,1,.4,1),aspect='auto',norm=TwoSlopeNorm(1,0,3),
        cmap=CM.reversed(),interpolation='bilinear')
    ct=ax.contour(xx,yy,gain,levels=[1,1.5,2,2.5],colors=INK,linewidths=.8)
    ax.clabel(ct,inline=True,manual=[(.16,.68),(.39,.71),(.70,.73),(.92,.88)],fontsize=8,fmt=lambda x:f'{x:g}×')
    ax.plot(q0,.96,'o',mec=INK,mew=1.05,mfc='white',ms=6)
    ax.annotate(r'$\xi=20$ bound',xy=(q0,.96),xytext=(.30,.89),
       arrowprops=dict(arrowstyle='-',color=INK,lw=.8),bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=1.3),fontsize=8.2)
    fig.colorbar(im,ax=ax,pad=.025,aspect=25,fraction=.045,ticks=[0,1,2,3],label='SNR gain')
    ax.set_xlabel('Probability of selecting the correct sector');ax.set_ylabel('Focus dwell retained')
    ax.set_xlim(0,1);ax.set_ylim(.4,1)
    arms=['empty','network','serial','pipe']
    names=['Static D','Static network A','Serial','Pipeline']
    for i,(metric,captext,ylab) in enumerate([('snr_vs_empty','Information gain under noisy localization','Information SNR / static D'),
        ('field_rmse','Whole-vector recovery, including misses','Normalized RMSE')]):
        ax=axes[1,i];title(ax,'cd'[i],captext)
        axes_grid(ax)
        for arm,m in zip(arms,'osDv'):
            ax.plot(levels,[table[r,24,arm][metric] for r in levels],marker=m,color=COLORS[arm],
                    ms=5,mec='white',mew=.6,lw=1.75)
        ax.set_xscale('log',base=2)
        ax.set_xticks(levels,[str(int(i)) for i in levels])
        ax.set_xlim(1.8,44)
        ax.set_ylabel(ylab);ax.set_xlabel(r'Full-strength probe / real noise SD  $\xi$')
        if not i:
            ax.set_ylim(.5,3.1);ax.set_yticks([.5,1,1.5,2,2.5,3])
        else:
            ax.set_yscale('log');ax.set_ylim(.007,2.3)
            ax.set_yticks([.01,.03,.1,.3,1],['0.01','0.03','0.1','0.3','1'])
            ax.annotate('Misses dominate',xy=(8,table[8,24,'serial'][metric]),xytext=(13,1.25),
              arrowprops=dict(arrowstyle='-',color=SLATE,lw=.8),fontsize=8.2)
    fig.legend(handles=legend(arms,names),ncol=4,loc='lower center',bbox_to_anchor=(.52,.006))
    emit(fig,'router')
if __name__=='__main__':figure()
