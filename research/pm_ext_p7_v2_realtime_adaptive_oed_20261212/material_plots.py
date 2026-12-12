"""Matched-budget recovery and spatial diagnostics. No outcome-dependent display limits."""
from plotstyle import *
from study import OBJECTS,TARGETS,SPARSE,KS,SNRS,source
from assess import result,verify_all
from io_utils import up,save
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.ndimage import label
def load_data():
    return {(a['target'],int(a['snr']),int(a['k']),a['arm']):a for a in read(EV/'scores.csv')}

def compression():
    a=load_data()
    q=read(U/'cavity/objects.csv')
    for r in q:
        tag=r['target'],int(r['snr']),int(r['k']),dict(serial='serial_native').get(r['arm'],'pipe' if r['arm']=='async' else r['arm'])
        a[tag]=r
    pec=sorted(set(r['target'] for r in q))
    methods=['empty','serial_native','pipe']
    fields=['rel_l2','h1_noisy_contrast_relative','h2_noisy_contrast_relative']
    fig,axs=plt.subplots(3,3,figsize=(10.8,8.3),sharex=True)
    fig.subplots_adjust(left=.095,right=.985,bottom=.15,top=.90,hspace=.29,wspace=.25)
    index=[]
    for col,(tag,names,txt) in enumerate([('classic',TARGETS,'Classic targets'),('sparse',SPARSE,'Off-center sparse targets'),('pec',pec,'High-Q cavity')]):
        head=txt+'  ('+str(len(names))+')'
        for row,f in enumerate(fields):
            ax=axs[row,col]
            if row==0:title(ax,'abc'[col],head)
            if row==2:
                ax.set_xticks(KS,[str(k) for k in KS])
                ax.set_xlabel('Purchased codes')
            if not col:ax.set_ylabel([r'Material $L_2$ ratio','H1 error ratio','H2 error ratio'][row])
            ax.axhline(1.05,c=RED,lw=.9,ls='--',zorder=1)
            ax.axhline(1.,c=LIGHT,lw=.9,zorder=1)
            axes_grid(ax)
            ymin=.94;ymax=1.10
            for b,sym in zip(methods,'osD'):
                v=np.array([[np.mean([np.log(a[n,s,k,b][f]/a[n,s,24,'empty'][f]) for s in SNRS]) for k in KS] for n in names])
                val=np.exp(v.mean(axis=0))
                lo,hi=np.exp((v.sum(axis=0)-v)/(len(names)-1)).min(0),np.exp((v.sum(axis=0)-v)/(len(names)-1)).max(0)
                ymin=min(ymin,lo.min());ymax=max(ymax,hi.max())
                for i,k in enumerate(KS):index.append(dict(panel=tag,k=k,arm=('serial' if tag=='pec' and b=='serial_native' else b),
                    metric=f,ratio=val[i],leave_one_min=lo[i],leave_one_max=hi[i]))
                ax.fill_between(KS,lo,hi,facecolor=COLORS[b],edgecolor='none',alpha=.09,lw=0)
                ax.plot(KS,val,marker=sym,markersize=5,markeredgecolor='white',mew=.5,color=COLORS[b],lw=1.6)
            ax.set_ylim(ymin-.06*(ymax-ymin),ymax+.08*(ymax-ymin))
            ax.yaxis.set_major_locator(mt.MaxNLocator(nbins=4))
            ax.set_xlim(7.3,24.7)
    fig.legend(handles=legend(methods,['Static D','Serial','Pipeline'])+[Line2D([],[],ls='--',color=RED,lw=1,label='5% tolerance')],ncol=4,
         loc='upper center',bbox_to_anchor=(.54,.995))
    fig.text(.095,.045,'Ratios use the 24-code static D of the same object and SNR.  Smaller is better.  Shading spans all leave-one-object-out means.',fontsize=8.6,color=SLATE)
    fig.text(.095,.019,'Open scans use the native serial controller.  PEC uses its primary serial controller.  Joint acceptance also requires IoU at both noise levels.',fontsize=8.3,color=SLATE)
    emit(fig,'compression')
    save(EV/'curve_data.csv',index)

def grid():
    rows=load_data()
    tags=[('serial_native',12),('serial_native',16),('serial_native',24),('pipe',12),('pipe',16),('pipe',24)]
    fields=['rel_l2','h1_noisy_contrast_relative','h2_noisy_contrast_relative','iou_30']
    fig,axes=plt.subplots(1,4,figsize=(11.25,7.7))
    fig.subplots_adjust(left=.17,bottom=.145,right=.989,top=.855,wspace=.115)
    order=[(t,s) for t in OBJECTS for s in SNRS]
    for j,(ax,f) in enumerate(zip(axes,fields)):
        data=np.array([[rows[t,s,k,b][f] for b,k in tags] for t,s in order])
        v=np.array([rows[t,s,24,'empty'][f] for t,s in order])[:,None]
        z=100*((v-data) if j==3 else data/v-1)
        norm=TwoSlopeNorm(0,-25,25) if j<3 else TwoSlopeNorm(0,-10,10)
        ax.imshow(z,cmap=CM,norm=norm,interpolation='none',aspect='auto')
        ax.set_xticks(range(6),['12','16','24']*2)
        ax.xaxis.tick_top();ax.tick_params(length=0)
        ax.set_yticks(np.arange(24),[f"{NAME[t].split('  /')[0]}   {s}" for t,s in order] if not j else ['']*24)
        ax.text(.25,1.056,'Serial',ha='center',transform=ax.transAxes,fontsize=8.8)
        ax.text(.75,1.056,'Pipeline',ha='center',transform=ax.transAxes,fontsize=8.8)
        ax.set_title(['(a)  Material (%)','(b)  H1 (%)','(c)  H2 (%)','(d)  IoU loss (pp)'][j],pad=40,fontsize=10.4)
        ax.axvline(2.5,color='white',lw=2)
        for i in range(1,12):ax.axhline(2*i-.5,c='white' if i!=6 else INK,lw=1 if i!=6 else 1.6)
        for i,q in np.ndindex(z.shape):
            value=z[i,q]
            disp=f'{value:+.0f}' if abs(value)>=.5 else '0'
            ax.text(q,i,disp,ha='center',va='center',fontsize=7.1 if abs(value)<100 else 6.,
               color='white' if abs(value)>.80*norm.vmax else INK)
        for side in ax.spines.values():side.set_visible(False)
    for x,y,w,label,norm in [(.2,.082,.42,'Change in error (%)',Normalize(-25,25)),(.777,.082,.184,'IoU loss (pp)',Normalize(-10,10))]:
        cb=fig.colorbar(ScalarMappable(cmap=CM,norm=norm),orientation='horizontal',cax=fig.add_axes((x,y,w,.013)),extend='both')
        cb.set_label(label,labelpad=1)
    fig.text(.57,.006,'Teal indicates improvement.  Each comparison uses 24-code static D on the same object and noise draw.',fontsize=8.4,ha='center',color=SLATE)
    emit(fig,'individual')

def labels(t,fine):
    # All fields use fixed cuts determined from geometry before inspecting any image.
    if t in SPARSE:
        with np.load(source(t)/'vault'/(t+'.npz')) as data:
            centers=data['centers']
            first=np.floor(24*(centers[0]/1.25+.5)).astype(int).clip(0,23)
            other=np.floor(24*(centers[-1]/1.25+.5)).astype(int).clip(0,23)
            return [int(first[2]),int(other[1]),int(first[0])]
    if t=='eccentric_core_shell':return list(np.round(np.stack(np.where(fine>3.9)).mean(1)).astype(int)[::-1])
    if t=='four_cubes':
        lab,_=label(fine>.3)
        return [int(round(np.where(lab==j)[k].mean())) for j,k in [(1,2),(2,1),(3,0)]]
    return [12,12,12]
def projection(x,theta=38,size=142):
    """Discrete volume rendering, with front-to-back alpha compositing."""
    col=plt.get_cmap('magma')
    a=np.radians(theta);n=len(x)
    y,q=np.mgrid[0:size,0:size]
    q=(q+.5-size/2)*1.65/size;y=(size/2-y-.5)*1.65/size
    trans=np.ones_like(y);rgb=np.zeros(y.shape+(3,),float)
    for d in np.linspace(.88,-.88,115):
        z=.46*d+.888*y;r=.888*d-.46*y
        ix=np.floor((np.array([r*np.cos(a)-q*np.sin(a),r*np.sin(a)+q*np.cos(a),z])+.5)*n).astype(int)
        ok=np.all((ix>=0)&(ix<n),axis=0)
        v=x[tuple(ix.clip(0,n-1))]
        alpha=ok*(v>=.3)*(.055+.32*v/5.5)
        rgb+=(alpha*trans*(.88+.23*d))[:,:,None]*col(v/5.5)[:,:,:3]
        trans*=1.-alpha
    return np.clip(rgb+trans[:,:,None]*np.array([.003,.002,.025]),0,1)

def plate(t,s,items):
    with np.load(source(t)/'vault'/(t+'.npz')) as v:
        truth=v['x_fine']
    ids=labels(t,truth)
    columns=[('truth',24,'Reference\n24³'),('empty',24,'Static D\n24 codes'),('serial_native',12,'Serial\n12 codes'),
       ('serial_native',16,'Serial\n16 codes'),('serial_native',24,'Serial\n24 codes'),('pipe',24,'Pipeline\n24 codes')]
    fig,axes=plt.subplots(4,len(columns),figsize=(10.4,7.45),gridspec_kw=dict(wspace=.05,hspace=.05))
    fig.subplots_adjust(left=.081,right=.925,top=.857,bottom=.07)
    fig.text(.082,.953,NAME[t]+f'   ·   {s} dB',fontsize=12.8,weight='bold',color=INK)
    fig.text(.925,.955,'Same physical field of view   /   native cells',fontsize=8.8,color=SLATE,ha='right')
    for j,(b,k,head) in enumerate(columns):
        if b=='truth':x=truth;footer='Fine truth'
        else:
            row=items[t,s,k,b];x=up(result((t,s,k,b))['x'])
            footer=f"L₂  {row['rel_l2']:.3f}   IoU  {row['iou_30']:.3f}"
        for i,y in enumerate([x[:,:,ids[0]].T,x[:,ids[1],:].T,x[ids[2],:,:].T,projection(x)]):
            ax=axes[i,j]
            if i<3:im=ax.imshow(y,cmap='magma',origin='lower',vmin=0,vmax=5.5,interpolation='nearest')
            else:ax.imshow(y,interpolation='none')
            if not i:ax.set_title(head,pad=6,fontsize=9.7)
            if i==3:ax.set_xlabel(footer,labelpad=5,fontsize=8)
            if not j:
                line=[f'x–y\nz = {ids[0]}',f'x–z\ny = {ids[1]}',f'y–z\nx = {ids[2]}','3D\nχ ≥ 0.3'][i]
                ax.set_ylabel(line,rotation=0,ha='right',va='center',labelpad=8,fontsize=9)
            ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
    cb=fig.colorbar(im,cax=fig.add_axes((.939,.31,.012,.504)),ticks=[0,1,2,3,4,5.5])
    cb.set_label(r'Real contrast  $\chi$',labelpad=3)
    fig.text(.082,.012,'Axes use zero-based 24³ reference indices. Reconstructions are piecewise constant on 12³. Volume opacity and lighting are fixed.',fontsize=8.2,color=SLATE)
    emit(fig,f'materials/{t}_{s}',pdf=(s==70 and t in ('hollow_cube','four_cubes','eccentric_core_shell','sparse_02','sparse_05')),dpi=165)
    return dict(target=t,snr=s,z=ids[0],y=ids[1],x=ids[2])
def main():
    verify_all()
    compression();grid()
    items=load_data()
    save(EV/'cuts.csv',[plate(t,s,items) for t in OBJECTS for s in SNRS])
if __name__=='__main__':main()
