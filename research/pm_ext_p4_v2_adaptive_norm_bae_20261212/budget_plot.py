"""Paired differences at equal versus endogenous spatial work. Original units and no resampling."""
from plots import *
def figure():
    old=read(RESULTS/'budget_choices.csv')
    new=read(RESULTS/'four_choices.csv')
    metrics=['rel_l2','iou_30','h1_sigma','h2_sigma']
    symbols=[('T10',RED,'o','Only nominal refines'),('T11',TEAL,'s','Both refine'),('T00',GREY,'D','Neither refines')]
    q={(r['key'],r['route']):r for r in old if int(r['k'])}
    packet=sorted(set(k for k,m in q))
    assert len(packet)==24
    fig,a=plt.subplots(2,4,figsize=(14.25,8.55),gridspec_kw=dict(height_ratios=(1.,.93)))
    fig.subplots_adjust(left=.072,right=.983,bottom=.118,top=.798,hspace=.66,wspace=.275)
    header(fig,'A corrected switch table can change the spatial budget',
        'Original six objects   /   Four nested fault counts per object   /   Positive values favor the correction in every panel')
    for j,(metric,head) in enumerate(zip(metrics,['Material   /   relative L2','Support   /   IoU','H1   /   σ','H2   /   σ'])):
        ax=a[0,j];sign=-1 if j==1 else 1
        title(ax,head)
        ax.axhline(0,color=INK,lw=1,alpha=.9);ax.set_xlim(-.24,2.24)
        if j==3:
            ax.set_yscale('symlog',linthresh=.75)
            ax.set_ylim(-22,10);ticks=[-15,-5,-1,0,1,5];ax.set_yticks(ticks,labels=[str(i).replace('-','−') for i in ticks])
        for pat,col,m,l in symbols:
            keys=[p for p in packet if q[p,'gate']['pattern']==pat]
            if not keys:continue
            def diff(i,b,c):return sign*(float(q[i,b][metric])-float(q[i,c][metric]))
            d=np.array([[diff(i,x,y) for x,y in [('mid','correct'),('nominal_gate','gate'),('plain23','correct23')]] for i in keys])
            shift={'T10':-.046,'T00':0.,'T11':.046}[pat]
            for dat in d:ax.plot(np.arange(3)+shift,dat,color=col,lw=.72,alpha=.33,marker=m,ms=3)
            ax.plot(np.arange(3)+shift,np.mean(d,axis=0),color=col,lw=2.,marker=m,ms=5.4)
        ax.set_xticks(range(3),['Both 18³','Gated','Both 23³'])
        ax.tick_params(axis='x',labelsize=9);ax.tick_params(axis='y',labelsize=9)
        if not j:ax.set_ylabel('Gain from changing the table')
        ax=a[1,j];ax.set_axisbelow(True);ax.grid(axis='x',color=GRID,lw=.65)
        ax.axvline(0,color=INK,lw=.9)
        for i in range(6):
            def val(name):return float(extract(new,route=name,target=f'u{300+i}')[0][metric])
            x=sign*(val('heat')-val('alert_gate'))
            y=sign*(val('plain23')-val('correct23'))
            ax.plot([x,y],[i,i],color=GRID,lw=2.)
            ax.scatter([x],[i],s=41,c=BLUE,zorder=3,edgecolor='white',linewidth=.5)
            ax.scatter([y],[i],s=39,c=PLUM,marker='D',zorder=4,edgecolor='white',linewidth=.5)
        ax.set_ylim(5.55,-.55)
        ax.set_yticks(range(6),labels=[str(300+i) if not j else '' for i in range(6)])
        ax.tick_params(labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=.09)
        if not j:ax.set_ylabel('New object')
        ax.set_xlabel(head,size=10)
    fig.text(.035,.410,'Six independent objects with four incorrect codes each',size=14,weight='bold')
    fig.text(.035,.375,'Below, the two comparisons use the same noisy packet. Each point is a difference for one object.',size=10,color=GREY)
    fig.text(.068,.849,'Thin lines show individual conditions. Bold lines show means. H2 uses a symmetric log scale above 0.75 σ.',size=9.5,color=GREY)
    fig.legend(handles=[Line2D([],[],marker=m,c=c,lw=1.5,label=l) for p,c,m,l in symbols],frameon=False,
               bbox_to_anchor=(.99,.884),loc='upper right',ncol=3,fontsize=9,columnspacing=1.2,handlelength=1.7)
    colorlegend(fig,['Contact or discrepancy rule vs. traditional thermal L2','Table correction only, both on 23³'],
                [BLUE,PLUM],['o','D'],y=.006)
    save(fig,'budget')
if __name__=='__main__':figure()
