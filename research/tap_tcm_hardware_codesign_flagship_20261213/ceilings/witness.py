"""Exact 8^3 calibration modes and posterior routing, no image smoothing."""
from figures import *
def chart():
    f=np.load(OUT/'finite_S3_balanced_0.1.npz')
    x=f['X'].reshape(2,16,8,8,8)
    v=(x[0]-x[1])*.5
    w=f['dwells']
    rid=f['rows']//N
    intervals=np.zeros((16,17))
    for j in range(16):
        intervals[:,j+1]=np.bincount(rid[j,4:],weights=w[j,4:]/16,minlength=16)
    intervals[:,0]=np.bincount(rid[0,:4],weights=w[0,:4]/4,minlength=16)
    assert abs(intervals.sum(axis=0)-1).max()<1e-10
    fig=plt.figure(figsize=(7.35,4.03))
    fig.subplots_adjust(top=.88,bottom=.15,left=.10,right=.995)
    side=fig.add_gridspec(1,2,width_ratios=[.79,1.21],wspace=.27)
    grid=side[0].subgridspec(4,3,hspace=.12,wspace=.04)
    cells=[]
    for row,j in enumerate([0,5,10,15]):
        ids=np.unravel_index(abs(v[j]).argmax(),(8,8,8))
        for col,k in enumerate([2,1,0]):
            ax=fig.add_subplot(grid[row,col])
            values=np.take(v[j],ids[k],axis=k).T
            m=ax.pcolormesh(values,cmap='RdBu_r',vmin=-.024,vmax=.024,shading='flat')
            ax.set(aspect='equal',xticks=[],yticks=[])
            for spine in ax.spines.values():spine.set_visible(False)
            if row==0:ax.set_title(['xy','xz','yz'][col],fontsize=8.,pad=2)
            if col==0:
                ax.text(-.08,.5,'Class %d\nμ = %.3f'%(j+1,x[:,j].mean()),ha='right',va='center',transform=ax.transAxes,fontsize=6.95)
            cells.append(ax)
    cbax=fig.add_axes([.115,.103,.25,.018])
    bar=fig.colorbar(m,cax=cbax,orientation='horizontal')
    bar.set_ticks([-.024,0,.024]);bar.ax.tick_params(labelsize=6.4,pad=1.)
    bar.set_label('Signed contrast change',size=7.4,labelpad=1.)
    ax=fig.add_subplot(side[1])
    m=ax.pcolormesh(intervals,cmap='PuBuGn',vmin=0,vmax=1.,edgecolors='#DAE3EC',linewidth=.3)
    ax.set_ylim(16,0)
    ax.set_xticks(np.arange(17)+.5,['P']+[str(k+1) for k in range(16)],fontsize=6.6)
    ax.set_yticks(np.arange(16)+.5,[f'{k:04b}' for k in range(16)],fontfamily='DejaVu Sans Mono',fontsize=6.3)
    ax.set_xlabel('Pilot (P) or inferred class',fontsize=7.5,labelpad=3)
    ax.set_ylabel('Feed selector word',fontsize=7.4,labelpad=3)
    ax.tick_params(axis='both',length=0,pad=3.)
    ax.axvline(1,lw=1,c=navy)
    ax.set_aspect('auto')
    ax.set_title('(b)   Fraction of dwell by feed route',loc='left',pad=7)
    fig.text(.025,.925,'(a)   Calibrated material changes',fontsize=9.1,weight='bold')
    for k,j in np.argwhere(intervals>=.1):
        val=intervals[k,j]
        ax.text(j+.5,k+.5,'%d'%round(100*val),ha='center',va='center',size=5.3,color='white' if val>.61 else navy)
    ax.text(.5,-.16,'Nonzero shares ≥ 10% are labeled in percent.',ha='center',va='center',size=6.55,transform=ax.transAxes)
    save(fig,'witness_modes')
if __name__=='__main__':chart()
