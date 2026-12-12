"""Generate matched native slices and physical endpoint figures from sealed scores only."""
import sys,os,argparse
from compare import *
os.environ.setdefault('MPLCONFIGDIR',str(ART/'mpl'))
sys.path.insert(0,str(PREV))
import plots as draw
from plots import plt, Line2D, INK, GREY, CM, SEQ, DIVERGE, GEO, SHORT, iso, clean
OUT=HERE/'figures'
draw.OUT=OUT
LABELS=('DBIM-LM','Fisher-VNA','FFT-CIE-I','Shape-Port',*M)
COLORS=('#455C72','#805133','#BF7617','#706478','#6B4B9B','#2E8868','#CC4B55','#006990')
MARKERS=('o','s','d','^')
STYLES=('--',':','-.','-')
def title(c,short=False):
    a,v=c.split('_e')
    return (SHORT if short else GEO)[a]+f'  ·  {int(v)}'+(' †' if c in DEV else '')
def save(fig,name,pdf=True):
    draw.save(fig,name,pdf=pdf)
def material(c,mode='formal'):
    if mode=='dev':
        lookup={k:v for k,v in old_records().items()}
        results=read(HERE/'dev'/'scores24.csv')
        lookup.update({(v['target'],v['method']):v for v in results})
        labels=(*LABELS[:4],M[0],M[-1]);colors=(*COLORS[:4],COLORS[4],COLORS[7])
    else:
        labels,colors=LABELS,COLORS
        lookup=retrieve()
    with np.load(ART.parent/'acquisition'/'vault'/(c+'.npz')) as file:
        fields=[file['x_fine']]
    for m in labels:
        if m not in M:
            p=ART.parent/'synthetic'/'formal'/'predictions'/'wall180'/(c+'_'+m+'.npz')
        else:
            r=lookup[c,m]
            f=r['ident']+'_'+m+'.npz'
            prefix='wall180' if float(r['paid_s'])>180 and mode=='formal' else 'full'
            p=ART/mode/'predictions'/prefix/f
        with np.load(p) as archive: fields.append(archive['x'])
    width=2.12*len(fields)
    fig=plt.figure(figsize=(width,9.65))
    gs=fig.add_gridspec(4,len(fields),left=.056,right=.988,bottom=.115,top=.836,
                     wspace=.071,hspace=.04,height_ratios=[1,1,1,1.11])
    a,b=c.split('_e')
    fig.text(.056,.968,GEO[a]+r'     $\epsilon_{r,\mathrm{peak}}^\prime = '+str(int(b))+'$',fontsize=17,weight='bold',va='center')
    fig.text(.988,.968,('DEVELOPMENT REPLAY' if c in DEV else 'PREVIOUSLY EXPOSED')+'    /    70 dB    /    180 s',
                 fontsize=10.4,weight='bold',ha='right',va='center',color=GREY)
    fig.text(.056,.924,'Native central sections     ·     independent 24³ reference     /     12³ archived     /     22³ current',
                fontsize=9.5,color=GREY)
    fig.text(.988,.924,'Upper pair    integrated error / IoU       Lower pair    H1 / H2 scattering error',
               fontsize=9.5,ha='right',color=GREY)
    for j,(x,heading) in enumerate(zip(fields,('Reference',*labels))):
        midx=len(x)//2
        for row,sl in enumerate([x[:,:,midx].T,x[:,midx,:].T,x[midx,:,:].T]):
            ax=fig.add_subplot(gs[row,j])
            im=ax.imshow(sl,cmap=CM,vmin=0,vmax=12,interpolation='nearest',origin='lower')
            ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(True);sp.set_linewidth(.5)
            if j==0:ax.set_ylabel(('XY','XZ','YZ')[row],rotation=0,labelpad=15,weight='bold',va='center')
            if row==0:
                pos=ax.get_position()
                mid=pos.x0+.5*pos.width
                fig.text(mid,pos.y1+.035,heading,ha='center',fontsize=10.9,weight='bold',
                   color=INK if j==0 else colors[j-1])
                if j:
                    r=lookup[c,heading]
                    metric=[float(r[q]) for q in EXACT]
                    text=f'{metric[0]:.3f}  /  {metric[1]:.3f}'
                else:text='24³'
                fig.text(mid,pos.y1+.010,text,ha='center',color=GREY,fontsize=9.6)
        ax=fig.add_subplot(gs[3,j],projection='3d')
        iso(ax,x)
        if j==0:fig.text(.029,.206,'3D',va='center',fontsize=9.5,weight='bold')
        txt=f'{metric[2]:.3f}  /  {metric[3]:.3f}' if j else 'x ≥ 0.30'
        fig.text(mid,.090,txt,fontsize=9.4,color=GREY,ha='center')
    cab=fig.add_axes([.344,.046,.37,.012])
    cb=fig.colorbar(im,cax=cab,orientation='horizontal',ticks=np.arange(0,13,2))
    cb.outline.set_visible(False)
    cb.ax.tick_params(size=0,labelsize=8.5)
    fig.text(.323,.048,'Real contrast  x',fontsize=9.6,ha='right',va='center')
    fig.text(.985,.046,'Iso-surface at 0.30    ·    common viewing angle',color=GREY,fontsize=9.5,ha='right')
    save(fig,('dev_' if mode=='dev' else 'material_')+c,mode=='formal' and c.endswith('09'))
def old_records():
    rows={}
    for r in read(PREV/'formal'/'scores24.csv'):
        if r['budget']=='wall180':
            r.update(native_fine_rel_l2=r['fine_rel_l2'],native_iou_30=r['iou_30'])
            rows[r['target'],r['method']]=r
    return rows
def heatmap():
    data=retrieve()
    fig,axs=plt.subplots(2,2,figsize=(14.9,10.6))
    fig.subplots_adjust(left=.079,right=.989,top=.881,bottom=.087,wspace=.217,hspace=.397)
    for a,(ax,k) in enumerate(zip(axs.ravel(),K)):
        A=np.array([[float(data[c,m][k]) for m in LABELS] for c in ALL])
        high=a==1
        U=A if high else 1-A/np.ceil(A.max()*4)*4
        ax.imshow(U,vmin=0,vmax=1,cmap=SEQ,aspect='auto',interpolation='nearest')
        for i,row in enumerate(A):
            for j,value in enumerate(row):
                col='white' if U[i,j]>.62 else INK
                ax.text(j,i,f'{value:.3f}',fontsize=9.3,color=col,ha='center',va='center')
                if U[i,j]==U[i].max():ax.plot([j-.25,j+.25],[i+.31]*2,color=col,lw=1.2)
            if i<8:ax.axhline(i+.5,color='white',lw=2.4 if i in (2,5) else .45)
        for j in range(7):ax.axvline(j+.5,color='white',lw=2.3 if j==3 else .44)
        ax.set_yticks(range(9),[title(c,True) for c in ALL],fontsize=8.7)
        ax.set_xticks(range(8),LABELS,rotation=24,rotation_mode='anchor',ha='right',fontsize=8.7)
        ax.tick_params(length=0,pad=5)
        ax.set_title(f'({chr(97+a)})  '+('Relative contrast error ↓','Volume IoU ↑','H1 scattering error ↓','H2 scattering error ↓')[a],
                     loc='left',weight='bold',fontsize=11.7,pad=9)
    fig.text(.079,.966,'High-contrast imaging on a common material grid',fontsize=17,weight='bold')
    fig.text(.989,.966,'24³ REFERENCE    /    12³ EVALUATION    /    180 s',fontsize=10.2,color=GREY,weight='bold',ha='right')
    fig.text(.079,.929,'Darker indicates better. The first four columns show previously sealed 12³ trajectories. The last four use 22³ forward models.',
             color=GREY,fontsize=9.7)
    fig.text(.989,.929,'†   Development case',color=GREY,fontsize=9.7,ha='right')
    save(fig,'overview')
def training(material=False):
    hist=read(FORMAL/'material_trace.csv')
    fig,axs=plt.subplots(3,3,figsize=(14.,9.3),sharex=True,sharey=True)
    fig.subplots_adjust(top=.823,left=.079,right=.979,wspace=.084,hspace=.298,bottom=.085)
    fig.text(.079,.96,'Integrated material error after full 22³ audits' if material else 'Scattering error after full 22³ audits',fontsize=17,weight='bold')
    fig.text(.979,.961,'FOUR TRAINING FREQUENCIES   /   180 s',ha='right',fontsize=10.,weight='bold',color=GREY)
    fig.text(.079,.924,'Curves begin after all coarser screening. Markers identify the selected physical candidate. Time includes the shared initialization.',
             fontsize=9.7,color=GREY)
    fig.text(.979,.924,'†   Development case',ha='right',fontsize=9.7,color=GREY)
    refs=retrieve()
    ymin,ymax=1e9,0.
    for ax,c in zip(axs.ravel(),ALL):
        clean(ax)
        ax.set_title(title(c),loc='left',weight='bold')
        for i,m in enumerate(M):
            rows=[r for r in hist if r['target']==c and r['method']==m and float(r['seconds'])<=180]
            x=np.array([float(r['seconds']) for r in rows])
            losses=np.array([float(r['train']) for r in rows])
            best=np.minimum.accumulate(losses)
            wins=np.maximum.accumulate(np.where(np.r_[True,np.diff(best)<0],np.arange(len(losses)),0))
            y=np.array([float(r['native_fine_rel_l2']) for r in rows])[wins] if material else best
            ymin=min(ymin,float(y.min()))
            ymax=max(ymax,float(y.max()))
            finish=min(float(refs[c,m]['paid_s']),180.)
            col=COLORS[4+i]
            ax.step(np.r_[x,finish],np.r_[y,y[-1]],where='post',color=col,ls=STYLES[i],lw=1.8 if i==3 else 1.38)
            ax.scatter([x[losses.argmin()]],[y[losses.argmin()]],marker=MARKERS[i],facecolors='white',edgecolors=col,s=22,lw=1,zorder=5)
        ax.set_yscale('log');ax.set_xscale('log')
        ax.set_xlim(4,192)
        ax.set_xticks([5,10,20,40,80,180],['5','10','20','40','80','180'])
        if material:ax.set_yticks([.15,.25,.35,.5,.7,1.,1.4],['0.15','0.25','0.35','0.50','0.70','1.00','1.40'])
        else:ax.set_yticks([.003,.01,.03,.1,.3,1],['.003','0.01','0.03','0.10','0.30','1.00'])
        ax.minorticks_off()
    axs[0,0].set_ylim(ymin*.84,ymax*1.19)
    for ax in axs[-1,:]:ax.set_xlabel('Wall time (s)')
    for ax in axs[:,0]:ax.set_ylabel('Relative error')
    handles=[Line2D([0],[0],color=COLORS[4+i],ls=STYLES[i],marker=MARKERS[i],mfc='white',ms=5,lw=2) for i in range(4)]
    fig.legend(handles,M,ncol=4,loc='upper center',bbox_to_anchor=(.5,.913),fontsize=10.3,frameon=False)
    save(fig,'material_progress' if material else 'training')
def switches():
    data=retrieve()
    fig,axs=plt.subplots(1,3,figsize=(14.8,6.4))
    fig.subplots_adjust(left=.077,right=.989,top=.758,bottom=.133,wspace=.26)
    for i,(ax,head) in enumerate(zip(axs,('Grid discrepancy','Soft wave source','Port feedback'))):
        A=np.array([[float(data[c,M[i+1]][k])-float(data[c,M[i]][k]) for k in K] for c in ALL])
        A*=np.array([100,-100,100,100])
        ax.imshow(A,cmap=DIVERGE,vmin=-15,vmax=15,aspect='auto',interpolation='nearest')
        for row in range(9):
            for col in range(4):
                u=A[row,col]
                label='0.0' if abs(u)<.05 else f'{u:+.1f}'
                ax.text(col,row,label,ha='center',va='center',fontsize=9.6,color='white' if abs(u)>9.7 else INK)
            if row<8:ax.axhline(row+.5,color='white',lw=2.2 if row in (2,5) else .6)
        for j in range(3):ax.axvline(j+.5,color='white',lw=.7)
        ax.set_xticks(range(4),['Error','−IoU','H1','H2'])
        ax.set_yticks(range(9),[title(c,True) for c in ALL],fontsize=8.6)
        ax.tick_params(length=0,pad=4)
        ax.set_title(f'({chr(97+i)})  {head}\n{M[i+1]}   −   {M[i]}',loc='left',fontsize=11,weight='bold',pad=9)
    fig.text(.077,.935,'Paired changes at fixed geometry priors and grid sizes',weight='bold',fontsize=16.8)
    fig.text(.989,.939,'24³ REFERENCE   /   180 s',fontsize=10.2,weight='bold',ha='right',color=GREY)
    fig.text(.077,.875,'Percentage points. Teal is better. The sign of IoU is reversed. Color limits are ±15 points.',fontsize=10.2,color=GREY)
    fig.text(.989,.875,'†   Development case',fontsize=9.7,ha='right',color=GREY)
    fig.text(.077,.030,'Each comparison holds the other preceding changes fixed. All nine conditions were previously exposed.',fontsize=9.5,color=GREY)
    save(fig,'ablation')
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--dev',action='store_true')
    pa.add_argument('--body',action='store_true')
    pa.add_argument('--main',action='store_true')
    args=pa.parse_args()
    if args.dev:
        for c in DEV:material(c,'dev')
    if args.main:heatmap();training();training(True);switches()
    if args.body:
        for c in ALL:material(c)
