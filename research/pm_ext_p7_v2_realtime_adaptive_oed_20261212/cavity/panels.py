"""All panels are computed from sealed arrays and final tables, without interpolation of images."""
from common import *
from paired import rows,index,f,gmean
from polish import final_path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import matplotlib.patheffects as effects
INK='#172e46';GREEN='#057969';ORANGE='#bd451b';PURPLE='#744ca1';SLATE='#496881';LIGHT='#c2cfd9'
BLUE='#2471ab';RED='#ab3148';GREY='#697886';MINT='#2e977e'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'axes.labelsize':9.2,'axes.titlesize':10.7,
                     'axes.linewidth':.65,'axes.titleweight':'bold','axes.labelcolor':INK,'text.color':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':LIGHT,'pdf.fonttype':42,'axes.titlepad':8,'legend.frameon':False})
LABELS={'empty':'Empty D','fi':'Network D','serial':'Serial','async':'Pipeline','oracle':'Amplitude oracle'}
PALETTE={'serial':GREEN,'async':BLUE,'empty':INK,'fi':GREY,'oracle':PURPLE}
def save(fig,path):
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.10,facecolor='white')
    fig.savefig(path.with_suffix('.png'),dpi=200,bbox_inches='tight',pad_inches=.10,facecolor='white')
    plt.close(fig)
def base(title,caption,size):
    fig=plt.figure(figsize=size)
    fig.text(.025,.956,title,fontsize=15,weight='bold',va='center')
    fig.text(.026,.909,caption,fontsize=9.9,va='center')
    return fig
def ticks(ax):
    ax.grid(axis='y',color='#dfE6eb',linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.2,pad=3)
def ratios(out):
    entries=rows(out/'objects.csv');by=index(entries)
    fig=base('More sensitivity to amplitude, little benefit to imaging',
             'Closed PEC cavity    /    24 codes in 12 s    /    paired geometric means across 70 and 80 dB    /    10 independent objects',(10.4,7.3))
    grid=fig.add_gridspec(2,2,left=.086,right=.975,bottom=.114,top=.819,wspace=.22,hspace=.46)
    ax=fig.add_subplot(grid[0,0])
    ax.set_title('A   Local amplitude SNR relative to empty D',loc='left')
    x=np.arange(10)+1
    def gain(key,arm,m='local_snr'):
        return np.array([gmean([f(by[t,s,24,arm],key)/f(by[t,s,24,'empty'],m) for s in SNRS]) for t in NAMES])
    full=gain('full_amp_upper_snr','empty');pool=gain('pool_amp_upper_snr','empty');act=gain('local_snr','serial')
    ax.vlines(x,act,full,color=LIGHT,linewidth=2.)
    for h,mark,color,txt in ((full,'^',PURPLE,'6,561 bound'),(pool,'s',SLATE,'544 bound'),(act,'o',GREEN,'Serial')):
        ax.scatter(x,h,c=color,s=29,marker=mark,label=txt,zorder=3)
    ax.axhline(2,color=RED,linestyle='--',linewidth=.9)
    ax.set_ylim(1.22,2.78);ax.set_xlim(.45,10.55);ax.set_xticks(x);ax.set_xlabel('Object ID')
    ax.legend(ncol=3,fontsize=8.4,loc='upper right',columnspacing=.8,handletextpad=.3);ticks(ax)
    ax=fig.add_subplot(grid[0,1])
    ax.set_title('B   Serial errors relative to empty D',loc='left')
    ax.axhline(1.,color=INK,lw=.8)
    for j,(m,color,text) in enumerate((('rel_l2',GREEN,'Material'),('h1_contrast_relative',ORANGE,'H1'),('h2_contrast_relative',PURPLE,'H2'))):
        w=gain(m,'serial',m)
        xx=x+(j-1)*.23
        ax.bar(xx,w-1,bottom=1,width=.20,color=color,label=text)
    ax.set_ylim(.80,1.57);ax.set_xticks(x);ax.set_xlabel('Object ID');ax.set_xlim(.45,10.55)
    ax.legend(ncol=3,fontsize=8.4,loc='upper left',columnspacing=.8,handlelength=1.3);ticks(ax)
    ax=fig.add_subplot(grid[1,0])
    ax.set_title('C   Short scans relative to 24-code empty D',loc='left')
    scores=rows(out/'contrasts.csv')
    for arm in ('serial','async'):
        group=[r for r in scores if r['arm']==arm and r['ref_arm']=='empty' and r['ref_k']=='24']
        group.sort(key=lambda r:int(r['k']))
        for metric,mark,lin in (('rel_l2_ratio','o','-'),('h1_noisy_contrast_relative_ratio','s','--'),('h2_noisy_contrast_relative_ratio','^',':')):
            y=[f(r,metric) for r in group]
            ax.plot(KS,y,marker=mark,linestyle=lin,color=PALETTE[arm],ms=4.4,lw=1.5)
    ax.axhline(1.05,color=RED,linestyle='--',lw=.85)
    ax.text(8.06,1.061,'1.05',color=RED,fontsize=8)
    ax.set_xticks(KS);ax.set_ylim(.96,1.46);ax.set_xlabel('Codes K   (total seconds = K / 2)')
    handles=[Line2D([0],[0],color=PALETTE[a],lw=2.5,label=LABELS[a]) for a in ('serial','async')]
    handles.extend(Line2D([0],[0],color=INK,marker=m,lw=0,ms=4,label=l) for m,l in zip(('o','s','^'),('Material','H1','H2')))
    ax.legend(handles=handles,fontsize=8,loc='upper right',ncol=2,columnspacing=.8,handlelength=1.4);ticks(ax)
    ax=fig.add_subplot(grid[1,1])
    ax.set_title('D   Local precision versus spatial diversity',loc='left')
    for arm in ('serial','async','oracle'):
        x0=gain('roi_trace_snr',arm,'roi_trace_snr')
        y=gain('logdet_truth',arm,'logdet_truth')
        ax.scatter(x0,y,s=27,marker={'serial':'o','async':'s','oracle':'^'}[arm],color=PALETTE[arm],label=LABELS[arm],alpha=.88)
    ax.axhline(1.,color=INK,lw=.8)
    ax.set_xlabel('ROI Fisher trace, square-root ratio')
    ax.set_ylabel('Projected log-det ratio',labelpad=2)
    ax.legend(fontsize=8.4,ncol=3,columnspacing=.6,handletextpad=.2,loc='upper right');ticks(ax)
    ax.set_ylim(top=1.025)
    fig.text(.025,.032,'All denominators use empty D in the 544-code pool. A is a scalar amplitude bound. D uses a 216-dimensional projection of the fine loaded tangent.',fontsize=8.7)
    save(fig,out/'headroom')

def clocks(work,out):
    fig=base('Wall-clock tails and the cost of a decision',
             'Mac M4    /    one BLAS thread    /    544 ternary states    /    measured compute with a simulated instrument clock',(10.2,5.2))
    g=fig.add_gridspec(1,2,left=.080,right=.976,top=.798,bottom=.225,wspace=.24)
    ax=fig.add_subplot(g[0,0]);ax.set_title('A   Decisions exceeding a time threshold',loc='left')
    main=rows(out/'rounds.csv');replay=rows(out/'timing_replay.csv')
    for a,m,c,label0,ls in ((main,'decision_s',INK,'Original scans, n = 660','-'),
                            ([v for v in replay if v['mode']=='original'],'wall_s',SLATE,'Full replay, n = 1,980','--'),
                            ([v for v in replay if v['mode']=='fast'],'wall_s',GREEN,'Incremental replay, n = 1,980','-')):
        y=np.sort([f(r,m)*1000 for r in a])
        ax.step(y,np.arange(len(y),0,-1)/len(y)*100,color=c,lw=1.7,ls=ls,where='pre',label=label0)
    for v,name in ((15,'15 ms'),(27.7,'27.7')):
        ax.axvline(v,color=ORANGE,linestyle=':',lw=1)
        ax.text(v+.6,104,name,color=ORANGE,size=8.4)
    ax.set_yscale('log');ax.set_ylim(.04,195);ax.set_xlim(.1,50)
    ax.set_xlabel('Wall time per batch (ms)');ax.set_ylabel('Share at or above threshold (%)')
    ax.legend(loc='lower left',fontsize=8);ticks(ax)
    ax=fig.add_subplot(g[0,1]);ax.set_title('B   Net amplitude SNR at fixed scan duration',loc='left')
    by=index(rows(out/'objects.csv'))
    x=np.linspace(0,1650,250)
    details=[]
    for t in NAMES:
        info=read(work/'diagnostics'/(t+'.npz'));fi=info['direction_FI']
        vals=[]
        for snr in SNRS:
            ids=[np.fromstring(by[t,snr,24,a]['code_ids'],sep=' ',dtype=int) for a in ('serial','empty')]
            a,b=ids
            ratio=np.sqrt((fi[a[:4]].sum()+(1-x/(16e3*t0(24)))*fi[a[4:]].sum())/fi[b].sum())
            vals.append(ratio)
            r=by[t,snr,24,'serial']
            details.append(dict(target=t,snr=snr,break_even_ms=f(r,'amp_lifetime_ms'),actual_mean_ms=f(r,'exposed_s')*200,
                                measured_ratio=f(r,'amp_snr')/f(by[t,snr,24,'empty'],'amp_snr')))
        z=np.sqrt(vals[0]*vals[1]);sel=t in ('qsp03','qsp05','qsp06')
        ax.plot(x,z,lw=1.9 if sel else 1.1,color={'qsp03':PURPLE,'qsp05':GREEN,'qsp06':ORANGE}.get(t,LIGHT),
                zorder=3 if sel else 1,label=t.upper() if sel else None)
    ax.axhline(1,color=INK,lw=.85)
    ax.fill_betweenx([.62,1.8],0,max(f(v,'decision_s') for v in main)*1000,color=GREEN,alpha=.22)
    ax.set_xlim(0,1650);ax.set_ylim(.62,1.8);ax.set_xlabel('Equal exposed delay per four-code decision (ms)')
    ax.set_ylabel('Amplitude SNR / 24-code empty D')
    ax.legend(loc='upper right',fontsize=8);ticks(ax)
    fig.text(.028,.090,'The shaded strip spans measured decisions. Each line keeps the actual 24-code serial path and reduces dwell after the four exploration codes.',fontsize=8.8)
    fig.text(.028,.049,'This sensitivity analysis fixes the path, so it does not predict a new closed loop under changed measurement noise.',fontsize=8.8)
    save_csv(out/'information_thresholds.csv',details)
    save(fig,out/'latency')

def image(ax,a,cmap,norm):
    im=ax.imshow(a.T,cmap=cmap,norm=norm,origin='lower',interpolation='nearest',extent=[-.5,.5,-.5,.5])
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    return im

def cuts(work,out):
    scores=index(rows(out/'objects.csv'))
    fig=base('A localized gain and a missed second target',
             '24 codes    /    70 dB    /    fine and inverse-grid reference cuts    /    cell averages on a common contrast scale',(10.5,10.8))
    g=fig.add_gridspec(9,7,left=.08,right=.983,top=.854,bottom=.067,wspace=.08,hspace=.06,
                        height_ratios=[1,1,1,.41,.33,1,1,1,.41])
    span=Normalize(0,4)
    for off,name in ((0,'qsp05'),(5,'qsp06')):
        ref=read(work/'vault'/(name+'.npz'))
        base0=ref['centers'][0]
        for j,arm in enumerate(('fine','coarse','empty','fi','serial','async','oracle')):
            if arm in ('fine','coarse'):
                x=ref['fine_x' if arm=='fine' else 'x']
                label0='Reference 12³' if arm=='fine' else 'Reference 6³'
            else:
                x=read(final_path(work,key(name,70,24,arm)))['x'].reshape(6,6,6)
                label0=LABELS[arm].replace('Amplitude oracle','Oracle')
            color=PALETTE.get(arm,INK)
            for i,(axis,side) in enumerate(((2,'xy'),(1,'xz'),(0,'yz'))):
                ax=fig.add_subplot(g[off+i,j])
                loc=base0[axis]
                if name=='qsp06' and side=='yz':loc=ref['centers'][1,axis]
                idx=int((loc+.5)*len(x))
                im=image(ax,np.take(x,idx,axis=axis),'magma',span)
                if j==0:ax.set_ylabel(side,rotation=0,va='center',fontsize=10.4,labelpad=14)
                if i==0:ax.set_title(label0,pad=5,fontsize=9.1,color=color)
            ax=fig.add_subplot(g[off+3,j]);ax.axis('off')
            if arm=='fine':block=(name.upper(),f"{ref['volume'].sum()*100:.1f}% occupied")
            elif arm=='coarse':block=('L₂    /    IoU','H1    /    H2')
            else:
                r=scores[name,70,24,arm]
                block=(f"{f(r,'rel_l2'):.3f} / {f(r,'iou_30'):.3f}",f"{100*f(r,'h1_contrast_relative'):.1f}% / {100*f(r,'h2_contrast_relative'):.1f}%")
            for i,txt in enumerate(block):ax.text(.5,.69-.40*i,txt,va='center',ha='center',fontsize=8.5,
                                                   color=color,weight='bold' if arm in ('serial','fine') else 'normal')
    cb=fig.colorbar(im,cax=fig.add_axes([.715,.952,.254,.012]),orientation='horizontal',ticks=[0,1,2,3,4])
    cb.ax.tick_params(labelsize=8,length=2,pad=2);fig.text(.7,.953,'χ',ha='right')
    fig.text(.024,.027,'Cuts pass through the first center, except the QSP06 yz plane through the second. Metrics use full volumes. H1 and H2 are contrast-normalized errors.',fontsize=8.8)
    save(fig,out/'slices')

def orthogonal(fig,cell,v,cm,norm):
    # Three true orthogonal planes through the cubical volume. No surface interpolation.
    ax=fig.add_subplot(cell,projection='3d')
    r=np.linspace(-.5,.5,13)
    p,t=np.meshgrid(r,r,indexing='ij')
    for d,i in enumerate((5,5,6)):
        data=np.take(v,i,axis=d)
        c=(r[i]+r[i+1])/2
        coords=[p,t];coords.insert(d,np.full_like(p,c))
        ax.plot_surface(*coords,facecolors=cm(norm(data)),rstride=1,cstride=1,shade=False,
                        antialiased=False,linewidth=0)
    ax.set_box_aspect((1,1,1),zoom=1.14)
    ax.view_init(elev=21,azim=30)
    ax.set_axis_off()
    return ax

def fields(work,out):
    pub=read(work/'public.npz')
    example=[];summary=[]
    for name in NAMES:
        ref=read(work/'vault'/(name+'.npz'))
        info=read(work/'diagnostics'/(name+'.npz'))
        truth=ref['fine_x'];support=truth>=.30
        roi=ref['x']>=.30
        power=info['power_map'].reshape(-1,12,12,12)
        density=power*(1+truth)[None]
        for snr in SNRS:
            case=read(work/'scans'/(key(name,snr,24,'serial')+'.npz'))
            basecase=read(work/'scans'/(key(name,snr,24,'empty')+'.npz'))
            for n in range(4,25,4):
                ids=case['code_ids'][:n]
                alt=basecase['code_ids'][n-4:n]
                J=(pub['J'][ids]/case['sigma'][:n,None,None]).reshape(-1,216)
                var=cho_solve(cho_factor(pub['prior']+J.T@J,check_finite=False),np.eye(216),check_finite=False).diagonal().reshape(6,6,6)
                if n<24:np.testing.assert_allclose(var.ravel(),case['variance'][n//4-1],rtol=1e-8)
                energy=density[ids[-4:]].mean(0)
                static=density[alt].mean(0)
                ratio=energy[support].mean()/static[support].mean()
                frac=energy[support].sum()/energy.sum()
                q=dict(target=name,snr=snr,through=n,average_density=energy.mean(),
                       roi_density=energy[support].mean(),empty_roi_density=static[support].mean(),
                       ratio=ratio,roi_share=frac,empty_share=static[support].sum()/static.sum(),
                       posterior_roi_variance=var[roi].mean(),posterior_global_variance=var.mean(),
                       x_slice=-.5/12)
                summary.append(q)
                if (name,snr)==('qsp06',70) and n in (4,8,16,24):
                    example.append((n,energy,static,var,q,truth))
        del info,power,density
    save_csv(out/'field_series.csv',summary)
    fig=base('Field energy across a two-target cavity scan',
             'QSP06    /    70 dB    /    four-code batches at equal incident power    /    one serial trajectory and its paired empty-D baseline',(10.5,9.8))
    g=fig.add_gridspec(4,4,left=.153,right=.895,bottom=.127,top=.854,hspace=.17,wspace=.1,height_ratios=[1.12,1,1,1])
    vmax=max(np.take(a[1],idx,axis=d).max() for a in example for d,idx in enumerate((5,5,6)))
    vmax2=max(a[j][5].max() for a in example for j in (1,2))
    cm=plt.get_cmap('inferno')
    vmin=min(a[3].min() for a in example);vmax3=max(a[3].max() for a in example)
    for j,(n,energy,static,var,q,truth) in enumerate(example):
        ax=orthogonal(fig,g[0,j],energy,cm,Normalize(0,vmax))
        ax.set_title(f'Codes {n-3}–{n}',pad=0)
        for i,array in enumerate((static[5],energy[5],var[2]),start=1):
            ax=fig.add_subplot(g[i,j])
            scale=Normalize(0,vmax2) if i<3 else Normalize(vmin,vmax3)
            im=image(ax,array,'inferno' if i<3 else 'viridis',scale)
            r=(np.arange(12)+.5)/12-.5
            ax.contour(r,r,truth[5].T,levels=[.30],colors=['#64f6fc' if i<3 else '#ffffff'],linewidths=.9)
            if i==2:
                label0=f"ROI ×{q['ratio']:.2f}"
                ax.text(.04,.055,label0,transform=ax.transAxes,fontsize=9.2,weight='bold',color='white',
                        path_effects=[effects.withStroke(linewidth=2,foreground='#16172a')])
            if j==3 and i in (2,3):
                rect=ax.get_position()
                cax=fig.add_axes([.908,rect.y0+.007,.013,rect.height-.014])
                cb=fig.colorbar(im,cax=cax)
                cb.ax.tick_params(length=2,pad=2,labelsize=7.8)
        if j==3:
            box=ax.get_position()
    for i,txt in enumerate(('Serial\n3D cuts','Empty D\nfield energy','Serial\nfield energy','Born posterior\nvariance')):
        rect=g[i,0].get_position(fig)
        fig.text(.14,(rect.y0+rect.y1)/2,txt,ha='right',va='center',weight='bold',fontsize=9.9)
    fig.text(.025,.076,'Energy is proportional to (1 + χ)|E|², averaged over the four sources and codes. Rows 2–3 share a scale. ROI ratios use the full 3D support.',fontsize=8.7)
    fig.text(.025,.049,'Contours show the true fine-grid support in the yz cut at x = −1/24 of the search width. The last row uses its enclosing coarse cell after each batch.',fontsize=8.7)
    fig.text(.025,.022,'Top row uses a common 3D scale. All fields use the loaded truth only after sealing. The controller uses a fixed empty chart.',fontsize=8.7)
    save(fig,out/'fields')
if __name__=='__main__':
    work=WORK if len(sys.argv)<2 else Path(sys.argv[1]);out=HERE if len(sys.argv)<3 else Path(sys.argv[2])
    ratios(out);clocks(work,out);cuts(work,out);fields(work,out)
