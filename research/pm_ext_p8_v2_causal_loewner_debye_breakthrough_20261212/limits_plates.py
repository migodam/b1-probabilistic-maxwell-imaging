"""Two-point material ambiguity and spatial projection error."""
from plates import *
from two_point import construct,SETS
from scipy.special import ndtr
def pairs():
    data=table('pair_distances')
    with np.load(RUN/'b'/'vault'/'d4.npz') as v:y=construct(v)
    fig=plt.figure(figsize=(8.12,5.09))
    grid=fig.add_gridspec(2,6,top=.906,bottom=.106,wspace=.74,hspace=.57,left=.085,right=.976,height_ratios=[.85,1.])
    for i,(label,caption) in enumerate(zip(SETS,['Uniform','3.90 mm blocks','1.95 mm blocks'])):
        ax=fig.add_subplot(grid[0,2*i:2*i+2])
        truth=(y[label,'plus'][0][1]-y[label,'minus'][0][1])
        img=ax.imshow(truth[:,:,16].T,cmap='RdBu_r',vmin=-1.2736,vmax=1.2736,origin='lower',
                        extent=(0.,31.2284,0.,31.2284),interpolation='nearest')
        ax.set(xlim=(5,26),ylim=(5,26),xticks=[6,16,26],yticks=[6,16,26])
        if i==0:ax.set_ylabel('y  (mm)')
        else:ax.set_yticklabels([])
        ax.set_xlabel('x  (mm)',labelpad=1)
        title(ax,'('+('abc'[i])+')  '+caption)
    pos=ax.get_position()
    axc=fig.add_axes([pos.x1+.044,pos.y0,.011,pos.height])
    fig.colorbar(img,cax=axc,ticks=[-1.2736,0.,1.2736],format='%.2f')
    axc.set_title(r'$\delta\Delta\epsilon$',fontsize=8.7,pad=9)
    left=fig.add_subplot(grid[1,:3])
    right=fig.add_subplot(grid[1,3:])
    for a in (left,right):clean(a)
    title(left,'(d)  Wave separation at 70 dB')
    title(right,'(e)  Optimal binary error')
    style=[(GRAY,'o','Uniform'),(TEAL,'s','3.90 mm'),(RED,'D','1.95 mm')]
    scales=np.linspace(45,102,391)
    for i,(k,(col,mark,tag)) in enumerate(zip(SETS,style)):
        for j,(block,lab) in enumerate([('coded','Training'),('all','All waves')]):
            d=at(data,'d',pattern=k,block=block)
            left.plot(i+(j-.5)*.32,d,marker=mark,color=col,mfc='white' if j else col,mew=1.4,ms=5.7)
            left.text(i+(j-.5)*.32,d*(.50 if i==1 and not j else 1.68),f'{d:.3g}',ha='center',fontsize=7.4,color=col)
            right.plot(scales,100*ndtr(-.5*d*10**((scales-70)/20)),ls='--' if j else '-',lw=1.45,color=col)
    left.set(yscale='log',xticks=[0,1,2],xticklabels=[q[2] for q in style],xlim=(-.55,2.55),
             ylabel='Mahalanobis distance  d',ylim=(.09,230))
    left.axhline(3.289707,c=INK,lw=.78,ls=':')
    left.text(-.485,4.25,'5% error',fontsize=7.1,color=INK)
    right.set(ylim=(-1.5,54),xlim=(45,102),xlabel='Noise setting  (dB)',ylabel='Error probability  (%)',xticks=[45,55,70,85,100])
    right.axvline(70,color=INK,lw=.7,ls=':')
    right.axhline(5,color=INK,lw=.7,ls=':')
    right.legend([Line2D([0],[0],ls=s,c=INK) for s in ['-','--']],['Training','All waves'],loc='lower left',
                 bbox_to_anchor=(.015,.22),handlelength=2.4,fontsize=7.1)
    left.text(.03,.03,'Filled   training      Open   all waves',transform=left.transAxes,fontsize=7.05,color=SLATE)
    save(fig,'b_pair')
def error_maps():
    d=table('b_span');relax=table('b_relaxation')
    fig,ax=plt.subplots(1,3,figsize=(8.15,3.74),gridspec_kw={'width_ratios':[1,1,1.38]})
    fig.subplots_adjust(wspace=.29,left=.06,right=.984,top=.85,bottom=.162)
    for j,(key,lab) in enumerate([('measured_rel16','(a)  Two poles'),('best_rel16','(b)  Linear limit')]):
        a=ax[j]
        title(a,lab)
        mat=np.array([[at(d,key,case=c,field=f,method='multi_JTV') for f in ('eps_inf','delta','sigma')] for c in CASES])
        cc=np.clip(np.log2(.30/mat),-1.6,1.6)
        a.imshow(cc,cmap=cm,vmin=-1.6,vmax=1.6,aspect='auto')
        for (i,k),v in np.ndenumerate(mat):
            a.text(k,i,f'{v:.3f}',ha='center',va='center',fontsize=7.15,
                color='white' if abs(cc[i,k])>1.26 else INK)
        a.set(xticks=range(3),xticklabels=[r'$\epsilon_\infty$',r'$\Delta\epsilon$',r'$\sigma_s$'],yticks=range(8),yticklabels=CASES)
        for s in a.spines.values():s.set_visible(False)
        a.tick_params(length=0)
        a.set_xticks([.5,1.5],minor=True);a.set_yticks(np.arange(.5,7),minor=True)
        a.tick_params(which='minor',length=0)
        a.grid(which='minor',color='white')
        a.axhline(3.5,c=INK,lw=.95)
    a=ax[2];clean(a,None)
    title(a,'(c)  Relaxation centroid')
    for i,k in enumerate(CASES):
        x=at(relax,'ref_ps',case=k)
        y=at(relax,'fit_ps',case=k)
        a.plot([x,y],[i,i],color='#B2C2C7',lw=1.6)
        a.plot(x,i,'o',color=INK,ms=4.2)
        a.plot(y,i,'D',mfc='white',mec=TEAL,ms=4.8,mew=1.2)
        a.text(16.45,i,f'{at(relax,"covered_strength",case=k)*100:.0f}%',ha='center',va='center',fontsize=7.7,color=SLATE)
    a.axvline(15.56,color=GRAY,ls=':',lw=.75)
    a.text(16.45,-.69,'Covered',ha='center',fontsize=7.,color=SLATE)
    a.set(ylim=(7.5,-.5),xlim=(8.65,17.3),xticks=[9,11,13,15],xlabel='Weighted time  (ps)',yticks=range(8),yticklabels=CASES)
    a.axhline(3.5,c=INK,lw=.85)
    a.legend([Line2D([],[],marker='o',ms=4,c=INK,ls=''),Line2D([],[],marker='D',mfc='white',mec=TEAL,ls='',ms=4)],
             ['Reference','Fitted'],ncol=2,bbox_to_anchor=(.13,-.27),loc='lower left',fontsize=7.4,handlelength=.8,columnspacing=1.)
    fig.text(.058,.016,'Relative L2 error    /    Green below 0.30, red above 0.30.',fontsize=7.5,color=SLATE)
    save(fig,'b_span')
if __name__=='__main__':pairs();error_maps()
