"""Vector figures. All numbers are read back from the public CSVs."""
from pb_ops import *
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl'))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.titlesize':8.9,'axes.titleweight':'bold',
    'xtick.labelsize':7.6,'ytick.labelsize':7.6,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
    'axes.edgecolor':'#8292a0','xtick.color':'#354d60','ytick.color':'#354d60','text.color':'#132e43','axes.labelcolor':'#132e43',
    'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False,'legend.fontsize':7.5,'xtick.major.size':2.5,
    'ytick.major.size':2.5,'lines.linewidth':1.32,'lines.markersize':4.,'mathtext.fontset':'dejavusans'})
navy='#194878';teal='#007b75';rust='#b04312';stone='#687683';pale='#e6eff2'
def done(fig,stem):
    d=HERE/'figures'
    for ext in ('pdf','svg'):
        meta={'CreationDate':None,'ModDate':None} if ext=='pdf' else {'Date':None}
        fig.savefig(d/(stem+'.'+ext),bbox_inches='tight',pad_inches=.055,metadata=meta)
    plt.close(fig)
def grid(ax):
    ax.grid(axis='y',ls='-',lw=.48,color='#d8e2ea')
    ax.set_axisbelow(True)
def one(rs,**k):
    items=[r for r in rs if all(r[key]==str(v) for key,v in k.items())]
    assert len(items)==1,(k,len(items))
    return items[0]
def mesh():
    rows=[r for r in csvrows(DATA/'E1_mesh_convergence.csv') if r['layout']=='S2' and r['background']=='sphere']
    fig,axes=plt.subplots(1,3,figsize=(7.14,2.8),gridspec_kw={'width_ratios':[1.03,1.1,1.04]})
    fig.subplots_adjust(left=.068,right=.985,bottom=.2,top=.77,wspace=.42)
    a,b,c=axes
    for ax in axes:grid(ax)
    a.set_title('(a)  S2 sphere, four tones',loc='left',pad=7)
    tags=['S12_rel','SA_rel','sigma512_rel']
    for j,k in enumerate(['F14','F18']):
        r=one(rows,contrast='finite_refine',reference=k,MHz=0)
        vals=[100*float(r[t]) for t in tags]
        x=np.arange(3)+(.19 if j else -.19)
        col=[navy,teal][j]
        h=a.bar(x,vals,.36,color=col,label=['14 to 18','18 to 22'][j])
        a.bar_label(h,fmt='%.1f',color=col,fontsize=7.4,padding=1)
    a.set_xticks(range(3),['12-port','Active','Spectrum'])
    a.set_ylim(0,11.3);a.set_yticks([0,2,4,6,8,10]);a.set_ylabel('Relative change (%)')
    a.legend(loc='upper center',ncol=2,columnspacing=.8,handlelength=1.1,handletextpad=.4,borderaxespad=.1)
    b.set_title('(b)  Diagonal sensitivity',loc='left',pad=7)
    for label,k,f,style,color in [('Alternating','checker',0,'s-',rust),('All flipped','all_flip',0,'o-',teal),('Flip at 3.00 GHz','all_flip',3000,'^--',navy)]:
        values=[100*float(one(rows,contrast=k,reference='F'+q,MHz=f)['sigma512_rel']) for q in ('14','18','22')]
        b.plot(range(3),values,style,color=color,mfc='white',mew=1.15,label=label)
        if f==0:
            for i,v in enumerate(values):
                b.annotate('%.2f'%v,(i,v),xytext=(0,6),textcoords='offset points',ha='center',color=color,fontsize=7.35)
    b.set_yscale('log');b.set_ylim(.024,10);b.set_xlim(-.29,2.29)
    b.set_yticks([.1,.3,1,3,10],['.1','.3','1','3','10'])
    b.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    b.set_xticks([0,1,2],['14×2','18×3','22×4']);b.set_ylabel('Spectrum drift (%)')
    b.legend(loc='lower center',bbox_to_anchor=(.5,.012),ncol=2,handlelength=1.24,handletextpad=.35,columnspacing=.8,
             fontsize=7.1,borderaxespad=0,labelspacing=.15)
    c.set_title('(c)  S2 after elimination',loc='left',pad=7)
    spec=csvrows(DATA/'local_spectra.csv')
    cert=csvrows(DATA/'E1_converged_certs.csv')
    c.axvspan(50.5,51.5,fc='#f8d9c8',lw=0)
    c.axhline(1,color=stone,ls=':',lw=.9)
    for key,col,mark in [('J18',navy,'o'),('J22',teal,'s')]:
        pts=[(int(r['j']),float(r['s'])) for r in spec if r['layout']=='S2' and r['case']==key and r['assembly']=='removed' and 49<=int(r['j'])<=68]
        cb=one(cert,case=key,assembly='removed')
        c.plot(*zip(*pts),marker=mark,color=col,mfc='white',ms=3.1,mew=.85,
               label=('18×3' if key=='J18' else '22×4')+'   '+cb['S2_plan']+' modes')
    c.text(50.1,2.27,'S1 cap = 51',c=rust,ha='left',va='center',fontsize=7.6)
    c.set_xlim(48.6,68.5);c.set_ylim(.48,2.39);c.set_yticks([.5,1,1.5,2])
    c.set_xticks([51,55,60,65]);c.set_xlabel('Mode index');c.set_ylabel('Singular value')
    c.legend(loc='upper right',bbox_to_anchor=(1.06,.933),handlelength=1.25,handletextpad=.42,labelspacing=.26,fontsize=7.25)
    done(fig,'E1_convergence')
def threshold():
    rows=csvrows(DATA/'E3_high_tau.csv')
    fig,(a,b,c)=plt.subplots(1,3,figsize=(7.13,2.6))
    fig.subplots_adjust(left=.069,right=.987,bottom=.19,top=.765,wspace=.38)
    markers=[('RWG','RWG baseline',navy,'o','-'),('J22','RWG 22×4',teal,'s','--'),('P7','Edge FEM P7',rust,'^','-.')]
    series=[('margin_kn','(a)  Known S1 cap','Count margin',(-.6,17)),('margin_el','(b)  Eliminated S1 cap','Count margin',(-.6,17)),
            ('sigma_kn_over_threshold','(c)  First mode past cap',r'$\sigma_{\mathrm{cap}_{\mathrm{kn}}+1}/\tau$',(.957,2.03))]
    for ax,(key,title,label,lim) in zip((a,b,c),series):
        grid(ax);ax.set_title(title,loc='left',pad=7)
        ax.axhline(0 if ax!=c else 1.,color=stone,ls=':',lw=.95)
        for case,name0,col,m,ls in markers:
            rs=sorted((r for r in rows if r['case']==case),key=lambda x:float(x['tau']))
            v=[float(r[key]) for r in rs]
            ax.plot(range(7),v,label=name0,color=col,ls=ls,marker=m,mfc='white',mew=1.1,ms=4)
        ax.set_xticks(np.arange(7),['.5','.75','1','1.5','2','3','5'])
        ax.set_xlim(-.28,6.48);ax.set_ylim(*lim);ax.set_ylabel(label);ax.set_xlabel(r'Threshold $\tau$')
        if ax!=c:ax.set_yticks([0,4,8,12,16])
        else:ax.set_yticks([1,1.25,1.5,1.75,2])
    h,l=a.get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(.51,1.01),ncol=3,fontsize=8.2,handlelength=2.55,columnspacing=2.9)
    done(fig,'E3_high_tau_gap')
def loss():
    rows=[r for r in csvrows(DATA/'E4_lossy_certs.csv') if r['assembly']=='removed']
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.76),sharey=True)
    fig.subplots_adjust(left=.076,right=.951,top=.76,bottom=.17,wspace=.125)
    for ax,case,title in zip(axes,['C0','C03'],[r'(a)  $\chi_0=1.5$, complex steps',r'(b)  $\chi_0=1.5-j0.3$, complex steps']):
        selected=[r for r in rows if r['case']==case]
        ax.set_title(title,loc='left',pad=7)
        grid(ax)
        for j,(k,color,label) in enumerate([('cap_el',stone,'S1 eliminated cap'),('cap_kn',rust,'S1 known cap'),('S2_plan',teal,'S2 eliminated count')]):
            x=np.arange(3)+(j-1)*.248
            h=ax.bar(x,[int(r[k]) for r in selected],.235,color=color,label=label)
            ax.bar_label(h,padding=1,fontsize=7.4,color=color)
        ax.set_xticks(range(3),[r'$\tau=1$',r'$\tau=2$',r'$\tau=3$'])
        ax.set_ylim(0,132);ax.set_yticks([0,30,60,90,120])
    axes[0].set_ylabel('Detectable directions')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.51,1.01),fontsize=8.15)
    done(fig,'E4_complex_loss')
def geometry():
    r=csvrows(DATA/'E2_unified_ablation.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,3.15),sharey=True)
    fig.subplots_adjust(left=.243,right=.987,top=.792,bottom=.155,wspace=.14)
    names=['Symmetric S1','Folded roof only','Shift only','Shift + stagger','Shift + tilt','Full array, flat roof','Asymmetric S2']
    ypos=np.arange(7)[::-1]
    for ax,title,field,xmax in ((a,'(a)  All directions','count',87),(b,'(b)  Odd subspace','odd',55)):
        ax.set_title(title,loc='left',pad=7)
        ax.set_yticks(ypos,names)
        ax.tick_params(axis='y',length=0,pad=6)
        ax.set_xlim(-5,xmax)
        ax.set_ylim(-.56,6.56)
        ax.set_xticks(np.arange(0,xmax-5,20 if field=='count' else 10))
        ax.set_xlabel('Detectable directions')
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x',color='#e1e9ee',lw=.5)
        ax.set_axisbelow(True)
        for idx,row in enumerate(r):
            y=ypos[idx]
            if idx==6:ax.axhspan(y-.48,y+.48,color='#e4f4f1',zorder=0,lw=0)
            if idx==5:ax.axhspan(y-.48,y+.48,color='#f3f6f8',zorder=0,lw=0)
            left,right=int(row['removed_'+field]),int(row['known_'+field])
            ax.plot([left,right],[y,y],color='#a2b3c1',lw=1.8,zorder=2)
            ax.scatter([left],[y],s=23,color=teal,marker='o',zorder=4)
            if left!=right:
                ax.scatter([right],[y],s=18,edgecolor=navy,facecolor='white',linewidth=1.2,marker='s',zorder=4)
                ax.annotate(str(left),(left,y),xytext=(-5.9,0),textcoords='offset points',fontsize=7.6,color=teal,ha='right',va='center',weight='bold')
            ax.annotate(str(right),(right,y),xytext=(5.65,0),textcoords='offset points',fontsize=7.65,color=navy if left!=right else teal,ha='left',va='center',weight='bold')
    handles=[Line2D([0],[0],marker='o',color=teal,ms=5,ls='',label='After assembly elimination'),Line2D([0],[0],marker='s',color=navy,mfc='white',mew=1.2,ms=4.5,ls='',label='Known assembly')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.56,1.005),ncol=2,columnspacing=2.4,handlelength=1.)
    done(fig,'E2_geometry')
if __name__=='__main__':mesh();geometry();threshold();loss()

