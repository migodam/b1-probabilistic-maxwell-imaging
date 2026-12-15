"""Vector failure diagrams from saved condition-wise measurements."""
from artwork import *
def paths():
    a=rows('H_results')
    fig,ax=plt.subplots(2,2,figsize=(9.25,6.7))
    title(fig,'Operating range of the two unseen responses','VPD-12     /     six objects per setting     /     a point below 0.30 passes both response tests')
    fig.subplots_adjust(left=.089,right=.972,wspace=.203,hspace=.53,bottom=.135,top=.765)
    for i in range(2):
        cases,lev,xlabel=([['ideal','phase1','phase2','phase5'],['0','1','2','5'],'Phase tolerance (degrees)'] if i==0 else
                         [['ideal','edge02','edge05'],['0','0.2','0.5'],'Edge tolerance (mm)'])
        full=[]
        for j,b in enumerate(['II','III']):
            area=ax[i,j]
            area.set_title('Band '+b+'    /    '+('port phase' if not i else 'box dimensions'),loc='left')
            area.set(yscale='log',xlim=(-.5,len(cases)-.5),xticks=np.arange(len(lev)),xticklabels=lev,xlabel=xlabel)
            if j==0:area.set_ylabel('max (H1, H2)')
            for k,(inp,color,mark,label) in enumerate([('raw',V,'s','Uncorrected'),('cal',T,'o','Empty corrected')]):
                dots=[];y=[]
                for n,key in enumerate(cases):
                    z=[v for v in a if v['instrument']==key and v['method']=='VPD' and v['band']==b and v['input']==inp]
                    assert len(z)==6
                    e=np.array([max(float(r['H1']),float(r['H2'])) for r in z])
                    assert e.min()>0
                    x=n+(-.119 if not k else .119)
                    dots.append(x);y.append(np.median(e));full.extend(e)
                    area.plot(x+np.linspace(-.074,.074,6),e,mark,ms=3.5,mew=.7,mfc='white',color=color,ls='',alpha=.92)
                    area.plot([x-.079,x+.079],[y[-1]]*2,c=color,lw=2.2)
                area.plot(dots,y,color=color,lw=1.,zorder=0,label=label)
            area.axhline(.30,color=O,ls=(0,(4,2)),lw=1.,zorder=0)
            area.grid(axis='y',lw=.6,color=light);area.set_axisbelow(True)
        from matplotlib.ticker import FuncFormatter,FixedLocator,NullLocator
        for area in ax[i]:
            area.set_ylim(min(full)*.68,max(.3,max(full))*1.4)
            ticks=[v for v in [.001,.003,.01,.03,.1,.3,1,3,10,30,100,300,1000] if area.get_ylim()[0]<v<area.get_ylim()[1]]
            area.yaxis.set_major_locator(FixedLocator(ticks))
            area.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:g}'))
            area.yaxis.set_minor_locator(NullLocator())
    for j,(color,lab) in enumerate([(V,'□  Uncorrected'),(T,'○  Empty corrected'),(O,'– –  0.30 limit')]):
        fig.text(.09+j*.205,.835,lab,size=8.6,weight='bold',color=color)
    fig.text(.691,.835,'Short horizontal lines show medians.',size=8,color=gray)
    fig.text(.089,.03,'Spacing denotes tested settings only.  Lines connect medians for the same six objects.  One fixed perturbation direction per axis.',size=7.8,color=gray)
    save(fig,'13_instrument_tolerances')
if __name__=='__main__':paths()
