"""Offline paired parity error analysis. All bars represent relative L² squared."""
from graphics import *

def render():
    t=now()
    entries=read('attribution.csv');summary=read('attribution_summary.csv')
    x=np.arange(6)+1
    fig,axs=plt.subplots(2,2,figsize=(9.25,5.92),layout='constrained')
    get=lambda arm,key:np.array([float(r[key]) for r in entries if r['arm']==arm])
    ax=axs[0,0]
    for i,(arm,name,style) in enumerate([('D_baseline','Baseline','o-'),('E_mobile','Mobile','s-')]):
        ax.plot(x,get(arm,'rel'),style,label=name,color=COL[i],ms=4)
    for k,name,marker,col in [('even_only_5grid_min','Even 5³ floor','^--',COL[3]),('any_5grid_min','Any 5³ floor','v:',COL[2])]:
        ax.plot(x,get('E_mobile',k),marker,color=col,label=name,ms=4,lw=1.12)
    axis(ax,'(a)  Common 60³ refinement','Material ID','Relative L² error')
    ax.set_ylim(.40,1.03);ax.set_xticks(x)
    ax.legend(frameon=False,ncol=2,loc='upper left',columnspacing=1.2)
    ax=axs[0,1]
    for i,(k,name) in enumerate([('even_gain','Even'),('odd_gain','Odd')]):
        vals=get('E_mobile',k)
        ax.bar(x+(i-.5)*.34,vals,.32,label=name,color=COL[i])
    axis(ax,'(b)  Baseline to mobile','Material ID','Decrease in relative error squared')
    ax.grid(False,axis='x');ax.set_xticks(x);ax.set_ylim(0,.239)
    ax.legend(frameon=False,ncol=2,loc='upper left')
    ax=axs[1,0]
    for i,(arm,name) in enumerate([('D_combined','Combined'),('E_mobile','Mobile')]):
        r=get(arm,'odd_gain')
        ax.bar(x+(i-.5)*.34,r,.32,color=COL[3] if i==0 else COL[1],label=name)
    ax.axhline(0,lw=.85,color='#25435b')
    axis(ax,'(c)  Change in the odd error term','Material ID','Decrease in relative error squared')
    ax.grid(False,axis='x');ax.set_xticks(x);ax.set_ylim(-.023,.144)
    ax.legend(frameon=False,ncol=2,loc='upper left')
    ax=axs[1,1]
    arms=['D_baseline','D_combined','E_mobile']
    names=['Baseline','Combined','Mobile']
    X=np.arange(len(arms));bottom=np.zeros(len(arms))
    for i,(k,name) in enumerate([('even','Even'),('odd','Odd')]):
        vals=np.array([get(a,'excess_'+k).mean() for a in arms])
        b=ax.bar(X,vals,.55,bottom=bottom,label=name,color=COL[i])
        for j,(u,v) in enumerate(zip(vals,bottom)):
            if u>.028:ax.text(j,v+u/2,f'{u:.3f}',color='white',fontsize=8,ha='center',va='center')
        bottom+=vals
    for j,u in enumerate(bottom):ax.text(j,u+.004,f'{u:.3f}',color='#183554',fontsize=8,ha='center',va='bottom')
    axis(ax,'(d)  Excess over the 5³ projection floor','Four-tone design','Mean excess squared error')
    ax.set_xticks(X,names);ax.set_ylim(0,.269)
    ax.legend(frameon=False,ncol=2,loc='upper right')
    ax.grid(False,axis='x')
    saveplot(fig,'attribution')
    save('decomposition_plot_cost.json',cost(t))
if __name__=='__main__':render()
