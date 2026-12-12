"""Post-hoc representation diagnostic. No search over reconstructions, no change to primary IoU."""
from plots import *
from score import THRESHOLDS
def summarize():
    tab=read(RESULTS/'fresh.csv');rows=[];pair=[]
    for i in range(200,206):
        target=f'u{i}';sub=OUT/'fresh'
        t=arrays(sub/'vault'/(target+'.npz'))
        truth=t['x_fine'];projection=move(t['x_projected'],24)
        for level in THRESHOLDS:
            cut=truth>=level;count=int(cut.sum())
            q=cut.reshape(12,2,12,2,12,2).sum((1,3,5))
            k=np.arange(1,q.size+1);hits=np.sort(q.ravel())[::-1].cumsum()
            iou=hits/(count+8*k-hits);best=int(np.argmax(iou))
            bound=float(iou[best])
            def assess1(z):
                mask=z>=level
                j=np.count_nonzero(mask&cut)
                return dict(iou=j/(int(mask.sum())+count-j),ratio=mask.sum()/count,
                    missing=(count-j)/count,extra=(mask.sum()-j)/count)
            oracle=assess1(projection)
            assert oracle['iou']<=bound+1.e-12
            for v in METHOD:
                for arm in ['mid','repeat','adapt']:
                    p=extract(tab,target=target,view=v,arm=arm)[0]
                    z=arrays(sub/'image'/f"{p['key']}_{p['method']}_{arm}.npz")['x']
                    a=assess1(move(move(z,12),24));b=assess1(move(z,24))
                    assert a['iou']<=bound+1.e-12
                    np.testing.assert_allclose(a['iou'],float(p['iou_'+str(round(level*100))]),atol=2.e-14)
                    rows.append(dict(target=target,view=v,arm=arm,level=level,count=count,ceiling=bound,
                        oracle_k=best+1,**{'truth_'+k:q for k,q in oracle.items()},
                        **{'project_'+k:q for k,q in a.items()},**{'latent_'+k:q for k,q in b.items()}))
    csvout('support',rows)
    summary=group(rows,['view','arm','level'],['ceiling']+[f'{k}_{s}' for k in ('truth','project','latent') for s in ('iou','ratio','missing','extra')])
    csvout('support_summary',summary)
    for v in METHOD:
        for h in THRESHOLDS:
            a,b=[[q for q in rows if q['level']==h and q['view']==v and q['arm']==m] for m in ['repeat','adapt']]
            assert [z['target'] for z in a]==[z['target'] for z in b]
            r=dict(view=v,level=h)
            for k in ('project_iou','latent_iou','project_ratio','latent_ratio'):
                d=np.array([w[k]-z[k] for w,z in zip(b,a)])
                r[k+'_delta']=np.median(d);r[k+'_sign']=f'{sum(d>0)}/{sum(d==0)}/{sum(d<0)}'
            pair.append(r)
    csvout('support_pairs',pair)
def plot():
    data=read(RESULTS/'support.csv')
    pair=read(RESULTS/'support_pairs.csv')
    fig,axes=plt.subplots(2,2,figsize=(12.4,7.8))
    fig.subplots_adjust(left=.079,right=.971,top=.797,bottom=.155,hspace=.5,wspace=.21)
    header(fig,'The support cost of reporting a coarse image',
        'Six new objects    /    Ideal 16 ports    /    24³ reference    /    All comparisons use the same inferred fields and the original thresholds')
    for ax,label,key in zip(axes.flat[:2],('a    Overlap at 0.30','b    Volume at 0.30'),('iou','ratio')):
        title(ax,label)
        z=extract(data,view='ideal',level=.3,arm='adapt')
        for i,q in enumerate(z):
            a=[float(q[r+'_'+key]) for r in ['project','latent','truth']]
            x=np.arange(-1,2)*.19+i
            ax.plot(x,a,c=GRID,lw=1.65)
            for j,(m,col) in enumerate(zip(('s','o','^'),(RED,TEAL,BLUE))):
                ax.plot(x[j],a[j],marker=m,color=col,ms=8,mew=.8,mec='white')
            if key=='iou':
                up=float(q['ceiling']);ax.plot([i-.3,i+.3],[up,up],ls='--',lw=1.25,c=GREY)
        if key=='ratio':ax.axhline(1,color=GREY,lw=1.1,ls='--')
        ax.set_xticks(range(6),[str(i) for i in range(200,206)])
        ax.set_ylabel('IoU' if key=='iou' else 'Volume / truth')
        ax.yaxis.set_major_locator(MaxNLocator(5))
    for j,(ax,key,head) in enumerate(zip(axes.flat[2:],('iou','ratio'),('c    Paired change in IoU','d    Paired change in volume ratio'))):
        title(ax,head)
        sub=extract(pair,view='ideal')
        for m,col,r in [('s',RED,'project'),('o',TEAL,'latent')]:
            ax.plot(THRESHOLDS,[float(q[r+'_'+key+'_delta']) for q in sub],color=col,lw=2,marker=m,ms=6)
        ax.set_xlabel('Contrast threshold')
        ax.set_ylabel('Median change vs. continuation')
        ax.axhline(0,ls='--',lw=1,color=GREY)
        ax.axvline(.3,ls=':',lw=1,color=GREY)
        ax.set_xticks(THRESHOLDS);ax.yaxis.set_major_locator(MaxNLocator(5))
    colorlegend(fig,['Estimate via 12³','Direct transfer from 23³','Exact material via 12³'],[RED,TEAL,BLUE],['s','o','^'],y=.061,fontsize=10)
    fig.text(.5,.034,'Dashed lines in the top row show the best possible block IoU and the true volume. Direct transfer does not change the official score.',
             size=9.9,ha='center',color=GREY)
    save(fig,'support')
if __name__=='__main__':summarize();plot()
