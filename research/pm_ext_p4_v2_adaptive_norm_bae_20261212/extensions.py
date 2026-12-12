"""Two pre-specified comparisons. Zero changes are left neutral and displayed as ties."""
from plots import *
from matplotlib.patches import Rectangle
import matplotlib.colors as colors
def resolution():
    extra=read(RESULTS/'refine_A_summary.csv')
    basic=read(RESULTS/'images_summary.csv')
    base=read(RESULTS/'frontier.csv')
    fields=['rel_l2','h1_sigma','h2_sigma']
    rows=[(n,v) for v in ('ideal','coded') for n in (12,16)]
    fig,axes=plt.subplots(2,2,figsize=(12.75,7.55))
    fig.subplots_adjust(left=.072,right=.972,bottom=.17,top=.79,wspace=.21,hspace=.48)
    header(fig,'When more voxels help more than extra steps',
        'Training discrepancy alone gates both extra passes. Each marker is a median over the same six objects. Lower errors are better.')
    labels=['Initial mid grid','Continue on mid grid','Refine if triggered'];cols=[BLUE,PLUM,TEAL];shapes=['s','^','o']
    for j,(ax,k,l) in enumerate(zip(axes.flat,fields+['cumulative'],
        ['a    Material error','b    Held probes','c    Off-band prediction','d    Additional full-wave time'])):
        title(ax,l)
        ax.set_xlim(-.46,3.46)
        ax.set_ylabel(['Relative L2','H1 (σ)','H2 (σ)','Median seconds per input'][j])
        labs=[]
        for i,(n,v) in enumerate(rows):
            first=extract(basic,n=n,view=v,arm='mid')[0]
            pair=[extract(extra,n=n,view=v,arm=u)[0] for u in ['repeat','adapt']]
            label=('Ideal ' if i<2 else 'Switched ')+str(n)+'³'
            if j==3:label+=f"  ({pair[1]['trigger_count']}/6)"
            labs.append(label)
            if j==0:
                y=.22 if v=='ideal' else .26
                ax.plot([i-.38,i+.38],[y,y],color=GREY,lw=1.2,ls='--')
            if j==3:
                for h,p in enumerate(pair):
                    x=i+(h-.5)*.28;y=float(p['extra_wall'])
                    ax.bar(x,y,.24,color=cols[h+1],zorder=3)
                    ax.annotate(f'{y:.1f}',(x,y),xytext=(0,4),textcoords='offset points',ha='center',size=9)
            else:
                y=[float(p[k]) for p in [first,*pair]]
                x=np.arange(-1,2)*.203+i
                ax.plot(x,y,c='#9fb3bc',lw=1.25)
                for h in range(3):ax.plot(x[h],y[h],marker=shapes[h],ms=8.5,mec='white',mew=.7,c=cols[h])
        ax.set_xticks(range(4),labs,fontsize=8.5 if j==3 else 9.2)
        ax.set_ylim(0,ax.get_ylim()[1]*1.15)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    colorlegend(fig,labels,cols,shapes,y=.073,fontsize=10)
    fig.text(.5,.043,'Dashed segments mark the material limits. Parentheses show triggered cases. Skips cost zero. Times exclude grid setup.',ha='center',size=10,color=GREY)
    save(fig,'extra_grid')
def heat():
    primary=read(RESULTS/'faults.csv');ex=read(RESULTS/'refine_C.csv');d=read(HERE/'codes/per_object.csv')
    methods=[('heat','base','mid','auto'),('mid','base','mid','auto'),('adapt','base','adapt','auto')]
    fields=['rel_l2','iou_30','h1_sigma','h2_sigma']
    titles=['Material','Support IoU','Held H1','Off-band H2']
    rows=['A   vs. thermal L2','B   Switch table only','C   With refinement']
    fig,axes=plt.subplots(3,4,figsize=(13.2,10.5))
    fig.subplots_adjust(left=.176,right=.976,bottom=.119,top=.837,wspace=.14,hspace=.345)
    header(fig,'Does every object benefit from a corrected switch table?',
        'Matched noise within each object    /    Columns within each panel give the number of faulty codes    /    Values are changes in the original units')
    cmap=colors.LinearSegmentedColormap.from_list('loss',[RED,'#fcf2e7','#f7f9fa','#d3eee5',TEAL])
    for i,(ar,m,ar1,m1) in enumerate(methods):
        fig.text(.017,[.836,.573,.309][i],rows[i],weight='bold',size=10.5)
        db=ex if ar=='adapt' else primary
        for j,key in enumerate(fields):
            ax=axes[i,j]
            if i==0:ax.set_title(titles[j],loc='center',fontsize=12.5,pad=32)
            clean=lambda q:float(q[key])
            mat=np.zeros((6,4));flags=mat.copy()
            for y,t in enumerate(TARGETS):
                for x in range(4):
                    a=extract(db,mode='parent',target=t,k=x+1)
                    p=clean(extract(a,arm=ar,method=m)[0]);q=clean(extract(a,arm=ar1,method=m1)[0])
                    mat[y,x]=(p-q)*(-1 if j==1 else 1)
                    flags[y,x]=int(extract(d,mode='parent',target=t,k=x+1)[0]['FN'])
            vmax=(.04,.04,2.,2.)[j]
            for y in range(6):
                for x in range(4):
                    v=mat[y,x];col=cmap(.5+.5*np.tanh(v/vmax))
                    ax.add_patch(Rectangle((x-.5,y-.5),1,1,fc=col,ec='white',lw=1.5))
                    s=('—' if v==0 else format(v,'+.3f' if j<2 else '+.2f'))
                    if v!=0 and float(s)==0:s='+' if v>0 else '−'
                    ax.text(x,y,s,fontsize=9.1,color='white' if abs(v/vmax)>1.1 else INK,ha='center',va='center')
                    if flags[y,x] and i:
                        ax.plot(x+.34,y-.34,ms=3.25,marker='o',color=PLUM)
            ax.set_xlim(-.5,3.5);ax.set_ylim(5.5,-.5);ax.set_aspect('auto')
            for sp in ax.spines.values():sp.set_visible(False)
            ax.xaxis.tick_top();ax.tick_params(length=0,pad=5);ax.set_xticks(range(4),range(1,5),fontsize=9)
            ax.set_yticks(range(6),NAMES if j==0 else ['']*6,fontsize=9.6)
    fig.text(.5,.066,'Green and +   improvement       Orange and −   degradation       Dash   exact tie       Dot   at least one missed contact in the input',
            ha='center',size=10.2,color=INK)
    fig.text(.5,.039,'A uses the original quadratic objective. B and C switch only the detector. Gain is the reduction in error, or the increase in IoU.',
            ha='center',size=9.6,color=GREY)
    save(fig,'by_object')
if __name__=='__main__':
    for name in sys.argv[1:] or ('A','C'):{'A':resolution,'C':heat}[name]()

