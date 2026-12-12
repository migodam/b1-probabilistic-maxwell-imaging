"""Scientific figures from sealed physical predictions and offline tables only."""
from pathlib import Path
import os,sys,csv,json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]/'.artifacts'/HERE.parent.name
SYN=ROOT/'synthetic'
OUT=HERE/'figures'
os.environ.setdefault('MPLCONFIGDIR',str(SYN/'mpl'))
sys.path.insert(0,str(SYN/'deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes

plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.titlesize':10,
    'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'text.color':'#192E45','axes.labelcolor':'#192E45','xtick.color':'#355166','ytick.color':'#355166',
    'axes.edgecolor':'#C6D0D9','savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'})
INK='#13273B'
GREY='#50677B'
RULE='#C4D1DB'
DARK='#174569'
METHODS=('DBIM-LM','Fisher-VNA','FFT-CIE-I','Soft-Wave','Port-Wave','Shape-LM','Shape-Soft','Shape-Port')
SHAPES=METHODS[-3:]
LABELS=('DBIM-LM','Fisher-VNA','FFT-CIE-I','Soft-Wave','Port-Wave','Shape-LM','Shape-Soft','Shape-Port')
COLORS=('#263A51','#8B5D45','#D48917','#7863B1','#A53373','#578140','#039F98','#00517C')
STYLES=('-','--','-','--','-','-.','--','-')
MARKERS=('o','v','s','d','D','P','^','o')
CASES=tuple(f'{s}_e{i:02d}' for s in ('shell','hollow','gap') for i in (6,9,12))
DEV=('shell_e09','hollow_e09')
METRICS=('rel_l2','iou_30','h1_contrast_relative','h2_contrast_relative')
HEADS=('Relative contrast error ↓','Volume IoU ↑','H1 scattering error ↓','H2 scattering error ↓')
GEO=dict(shell='Eccentric core–shell',hollow='Hollow cube',gap='Coupled pair')
SHORT=dict(shell='Shell',hollow='Hollow',gap='Pair')
CM=LinearSegmentedColormap.from_list('real contrast',
    ['#F4F6F7','#C2DDE9','#7EBDCD','#2795A4','#136780','#29446B','#271B49'])
SEQ=LinearSegmentedColormap.from_list('rank',
    ['#F4F6F8','#D4E3ED','#93C6DA','#4698AD','#166078','#182F53'])
DIVERGE=LinearSegmentedColormap.from_list('ablation',
    ['#005069','#47A6B0','#F5F7F7','#DE8964','#922F49'])

def title(c,short=False):
    name,level=c.split('_e')
    return (SHORT if short else GEO)[name]+f'  ·  {int(level)}'+(' †' if c in DEV else '')
def rows(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def index(name='formal',grid=24,budget='wall180'):
    return {(r['target'],r['method']):r for r in rows(HERE/name/f'scores{grid}.csv') if r['budget']==budget}

def save(fig,name,pdf=False,preview=False):
    root=SYN if preview else OUT
    root.mkdir(exist_ok=True,parents=True)
    path=root/name
    fig.savefig(path.with_suffix('.png'),dpi=100 if preview else 190,pad_inches=.06,bbox_inches='tight')
    if pdf and not preview:
        fig.savefig(path.with_suffix('.pdf'),dpi=250,pad_inches=.06,bbox_inches='tight')
    plt.close(fig)

def iso(ax,x):
    n=len(x)
    ax.set_proj_type('ortho')
    ax.view_init(elev=23,azim=-54)
    ax.set_box_aspect((1,1,1),zoom=1.20)
    ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),zlim=(-.02,1.02))
    ax.set_axis_off()
    for i in (0,1,2):
        for a,b in ((0,0),(0,1),(1,0),(1,1)):
            edge=np.roll(np.array([[0.,a,b],[1.,a,b]]),i,axis=1)
            ax.plot(*edge.T,color='#A4B6C3',lw=.39,alpha=.6,zorder=-2)
    if np.max(x)<.3:return
    verts,faces,_,_=marching_cubes(np.pad(x.astype(np.float32),1),level=.3,allow_degenerate=False)
    triangles=(verts[faces]-.5)/n
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    shade=np.clip(normals@np.array([-.52,.37,-.78]),0.,1.)
    side=np.abs(normals@np.array([.36,-.8,.46]))
    light=.14+.56*shade+.18*side
    rgb=np.array([.05,.22,.38])[None]+light[:,None]*np.array([.52,.61,.52])
    surf=Poly3DCollection(triangles,facecolors=np.clip(rgb,0,1),edgecolors='none',
                      linewidths=0,antialiased=False,rasterized=True)
    ax.add_collection3d(surf)

def material(c,preview=False):
    if preview:
        assert c in DEV
        groups=['dev3','dev3','dev1','dev3','dev3','dev2','dev2','dev2']
        records={k:v for group in groups for k,v in index(group,budget='full').items()}
        budget='full'
    else:
        groups=['formal']*8
        records=index()
        budget='wall180'
    fields=[np.load(ROOT/'acquisition'/'vault'/(c+'.npz'))['x_fine']]
    for batch,m in zip(groups,METHODS):
        fields.append(np.load(SYN/batch/'predictions'/budget/(c+'_'+m+'.npz'))['x'])
    fig=plt.figure(figsize=(18.7,9.40))
    gs=fig.add_gridspec(4,9,left=.060,right=.988,bottom=.107,top=.853,
              wspace=.066,hspace=.065,height_ratios=[1,1,1,1.09])
    name,level=c.split('_e')
    fig.text(.060,.962,GEO[name]+r'     $\epsilon_{r,\mathrm{peak}}^\prime = '+str(int(level))+'$',
             fontsize=17,weight='bold',va='center')
    fig.text(.987,.962,('DEVELOPMENT' if c in DEV else 'HELD MATERIAL')+'     /     70 dB     /     180 s',
             fontsize=10,weight='bold',ha='right',va='center',color=GREY)
    fig.text(.060,.918,'Native central sections     ·     24³ independent reference     /     12³ reconstruction',
             fontsize=10,color=GREY)
    fig.text(.987,.918,'Upper pair    relative error  /  IoU          Lower pair    H1  /  H2 scattering error',
             fontsize=10,ha='right',color=GREY)
    labels=('Reference',)+LABELS
    for j,(x,heading) in enumerate(zip(fields,labels)):
        n=len(x)
        for k,im in enumerate([x[:,:,n//2].T,x[:,n//2,:].T,x[n//2,:,:].T]):
            ax=fig.add_subplot(gs[k,j])
            h=ax.imshow(im,cmap=CM,vmin=0,vmax=12,origin='lower',interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True);spine.set_linewidth(.53)
            if not j:ax.set_ylabel(('XY','XZ','YZ')[k],rotation=0,labelpad=16,weight='bold',va='center')
            if not k:
                pos=ax.get_position()
                mid=pos.x0+pos.width/2
                fig.text(mid,pos.y1+.031,heading,ha='center',fontsize=10.7,
                      weight='bold',color=INK if j==0 else COLORS[j-1])
                if j:
                    r=records[c,METHODS[j-1]]
                    pair=[float(r[q]) for q in METRICS]
                    lab=f'{pair[0]:.3f}  /  {pair[1]:.3f}'
                else:
                    lab='24³'
                fig.text(mid,pos.y1+.009,lab,color=GREY,fontsize=9.2,ha='center')
        ax=fig.add_subplot(gs[3,j],projection='3d')
        iso(ax,x)
        if not j:
            fig.text(.032,.195,'3D',fontsize=10,weight='bold',ha='center')
            fig.text(mid,.088,'x ≥ 0.30',fontsize=9,color=GREY,ha='center')
        else:
            fig.text(mid,.088,f'{pair[2]:.3f}  /  {pair[3]:.3f}',fontsize=9.2,color=GREY,ha='center')
    bar=fig.add_axes([.350,.042,.377,.012])
    cb=fig.colorbar(h,cax=bar,orientation='horizontal',ticks=np.arange(0,13,2))
    cb.outline.set_visible(False)
    cb.ax.tick_params(size=0,labelsize=8.5)
    fig.text(.327,.045,'Real contrast  x',fontsize=9.5,ha='right',va='center')
    fig.text(.987,.043,'Iso-surface at 0.30    ·    common viewing angle',color=GREY,fontsize=9,ha='right')
    save(fig,'material_'+c,pdf=c.endswith('09'),preview=preview)

def legend(fig,top=1.0):
    lines=[Line2D([0],[0],color=c,lw=2,ls=l,marker=m,markerfacecolor='white',markersize=4)
                   for c,l,m in zip(COLORS,STYLES,MARKERS)]
    fig.legend(lines, LABELS,loc='upper center',ncol=8,frameon=False,bbox_to_anchor=(.5,top),fontsize=9.3)

def clean(ax):
    ax.grid(True,axis='both',color='#D4E0E7',lw=.55,alpha=.9)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=3,labelsize=8.6)

def score_map():
    r=index()
    fig,axs=plt.subplots(2,2,figsize=(14.4,10.3))
    fig.subplots_adjust(left=.078,right=.988,top=.884,bottom=.088,wspace=.213,hspace=.39)
    for k,(ax,m) in enumerate(zip(axs.ravel(),METRICS)):
        vals=np.array([[float(r[c,z][m]) for z in METHODS] for c in CASES])
        high=m=='iou_30'
        vmax=1 if high else max(1.25,np.ceil(vals.max()*4)/4)
        norm=vals/vmax if high else 1-vals/vmax
        ax.imshow(norm,cmap=SEQ,vmin=0,vmax=1,aspect='auto',interpolation='nearest')
        for i in range(len(CASES)):
            best=np.argmax(norm[i])
            for j in range(8):
                color='white' if norm[i,j]>.60 else INK
                ax.text(j,i,f'{vals[i,j]:.3f}',color=color,ha='center',va='center',fontsize=9.2,
                        weight='bold' if best==j else 'normal')
                if best==j:
                    ax.plot([j-.26,j+.26],[i+.31,i+.31],lw=1.2,color=color)
        ax.set_yticks(range(9),[title(c,True) for c in CASES],fontsize=8.65)
        ax.set_xticks(range(8),LABELS,fontsize=8.65,rotation=25,ha='right',rotation_mode='anchor')
        ax.tick_params(length=0,pad=5)
        for i in range(8):
            ax.axhline(i+.5,color='white',lw=2.3 if i in (2,5) else .5)
        for j in range(7):
            ax.axvline(j+.5,color='white',lw=2.3 if j in (2,4) else .45)
        ax.set_title(f'({chr(97+k)})  '+HEADS[k],loc='left',pad=9,fontsize=11.7,weight='bold')
    fig.text(.078,.971,'Four endpoints for each material condition',weight='bold',fontsize=17)
    fig.text(.988,.972,'24³ REFERENCE    /    12³ INVERSION    /    180 s',ha='right',fontsize=10,color=GREY,weight='bold')
    fig.text(.078,.936,'Darker cells indicate better results within each panel. The best value in each row is underlined.',
             fontsize=10,color=GREY)
    fig.text(.988,.936,'†  Previously exposed development case',ha='right',fontsize=10,color=GREY)
    save(fig,'overview',True)

def trajectories():
    paths={}
    for r in rows(HERE/'formal'/'trajectory.csv'):
        if int(r['nf'])==4:
            paths.setdefault((r['target'],r['method']),[]).append(r)
    return paths

def convergence():
    paths=trajectories()
    for offline in (False,True):
        fig,axs=plt.subplots(3,3,figsize=(14,10.2),sharex=True,sharey=True)
        fig.subplots_adjust(top=.815,left=.068,right=.98,wspace=.107,hspace=.32,bottom=.085)
        for k,(ax,c) in enumerate(zip(axs.ravel(),CASES)):
            clean(ax)
            ax.set_title(title(c),loc='left',weight='bold',pad=5)
            for i,m in enumerate(METHODS):
                tx=[]
                val=[]
                low=np.inf
                for r in paths[c,m]:
                    u=float(r['objective'])
                    if float(r['seconds'])>180 or u>=low:continue
                    low=u
                    tx.append(float(r['seconds']))
                    val.append(float(r['rel_l2' if offline else 'train_delta']))
                col=COLORS[i]
                ax.step(tx,val,where='post',color=col,lw=1.9 if i==7 else 1.3,
                        ls=STYLES[i],alpha=.92)
                ax.scatter([tx[-1]],[val[-1]],s=18,marker=MARKERS[i],zorder=12,
                        facecolor='white',edgecolor=col,lw=1.1)
            ax.set_xscale('symlog',linthresh=1,linscale=.5)
            ax.set_xlim(0,189)
            ax.set_xticks([0,1,5,20,60,180],['0','1','5','20','60','180'])
            if offline:
                ax.set_ylim(0,max(1.85,ax.get_ylim()[1]))
            else:
                ax.set_yscale('log')
                ax.set_ylim(.006,2)
                ax.set_yticks([.01,.03,.1,.3,1],['0.01','0.03','0.10','0.30','1.00'])
            ax.tick_params(which='minor',length=0)
            if k%3==0:ax.set_ylabel('Relative contrast error' if offline else 'Scattering error')
            if k>=6:ax.set_xlabel('Wall time (s)')
        fig.text(.068,.961,'Material error of the selected candidate' if offline else 'Training error of the selected candidate',
             weight='bold',fontsize=16)
        fig.text(.98,.961,'FOUR-FREQUENCY AUDITS    /    180 s',ha='right',fontsize=10,color=GREY,weight='bold')
        fig.text(.068,.931,'Each update follows the minimum audited, regularized objective. Markers denote the final selection.',
             color=GREY,fontsize=10)
        fig.text(.98,.931,'†  Development case',color=GREY,ha='right',fontsize=10)
        legend(fig,.91)
        save(fig,'convergence_material' if offline else 'convergence_training',True)

def ablations():
    rec=index()
    fig,axs=plt.subplots(1,3,figsize=(14.4,5.8))
    fig.subplots_adjust(left=.081,top=.768,bottom=.145,right=.977,wspace=.293)
    labels=('Wave relaxation','Port feedback','Port feedback')
    space=('Shape','Voxel','Shape')
    for k,(ax,a,b) in enumerate(zip(axs,['Shape-Soft','Port-Wave','Shape-Port'],['Shape-LM','Soft-Wave','Shape-Soft'])):
        changes=np.array([[float(rec[c,a][d])-float(rec[c,b][d]) for d in METRICS] for c in CASES])
        changes[:,1]*=-1
        ax.imshow(changes*100,aspect='auto',cmap=DIVERGE,vmin=-25,vmax=25,interpolation='nearest')
        for i,c in enumerate(CASES):
            for j,f in enumerate(changes[i]):
                ax.text(j,i,f'{100*f:+.1f}',va='center',ha='center',fontsize=9.6,
                        color='white' if abs(f)>.169 else INK)
        ax.set_yticks(range(9),[title(c,True) for c in CASES],fontsize=8.55)
        ax.set_xticks(range(4),['Contrast','−IoU','H1','H2'])
        ax.tick_params(length=0,pad=5)
        for i in range(8):ax.axhline(i+.5,color='white',lw=2.3 if i in (2,5) else .5)
        for j in range(3):ax.axvline(j+.5,color='white',lw=.6)
        ax.set_title(f'({chr(97+k)})   {space[k]}   ·   {labels[k]}\n{a}  −  {b}',loc='left',pad=9,
                    fontsize=10.7,weight='bold',linespacing=1.5)
    fig.text(.081,.96,'Paired changes on the same physical measurements',fontsize=16,weight='bold')
    fig.text(.977,.96,'24³ REFERENCE    /    180 s',ha='right',fontsize=10,weight='bold',color=GREY)
    fig.text(.081,.90,'Changes in percentage points. Negative values favor the first method. IoU is sign-reversed.',
             color=GREY,fontsize=10)
    fig.text(.977,.90,'†  Development case',ha='right',color=GREY,fontsize=10)
    fig.text(.081,.047,'Teal indicates improvement. Red indicates deterioration. Color limits are ±25 percentage points.',
           fontsize=9.7,color=GREY)
    save(fig,'paired_changes',True)

def classic():
    fig,axs=plt.subplots(1,3,figsize=(14.3,4.95),sharey=True,sharex=True)
    fig.subplots_adjust(left=.067,right=.981,bottom=.152,top=.724,wspace=.146)
    for row,ax in enumerate(axs):
        clean(ax)
        for j in range(3):
            c=CASES[row*3+j]
            data=json.loads((SYN/'formal'/'runs'/(c+'_FFT-CIE-I.json')).read_text())
            h=data['cie_history']
            color=('#B3435B','#20768C','#4B422F')[j]
            for st in (0,1):
                t=[v for v in h if v['stage']==st and v['coefficient_rms'] is not None]
                x=[v['stage_step'] for v in t];y=[v['coefficient_rms'] for v in t]
                if x:
                    ax.plot(x,y,color=color,lw=1.2,ls='--' if st else '-')
                    ax.scatter(x[-1],y[-1],edgecolor=color,facecolor='white',s=22,marker='s' if st else 'o',zorder=8)
        ax.set_xscale('log');ax.set_yscale('log')
        ax.set_title(GEO[CASES[row*3].split('_')[0]],weight='bold',loc='left',pad=8)
        ax.axhline(1e-3,lw=.9,ls=':',c=INK)
        ax.set_xlim(1,1100)
        ax.set_ylim(4e-4,2.)
        ax.tick_params(which='minor',length=0)
        ax.set_xlabel('Within-stage update')
    axs[0].set_ylabel('Relative coefficient change')
    fig.text(.067,.951,'FFT-CIE-I coefficient convergence',weight='bold',fontsize=16)
    fig.text(.981,.951,'ORIGINAL TWO-STAGE ITERATION    /    ALL PAID STEPS',ha='right',color=GREY,weight='bold',fontsize=10)
    fig.text(.067,.86,'Solid, circles     β = 6       /       Dashed, squares     β = 1       /       Dotted     0.001 threshold',color=GREY,fontsize=10)
    fig.legend([Line2D([],[],lw=2,c=v) for v in ('#B3435B','#20768C','#4B422F')],
                ['Peak 6','Peak 9','Peak 12'],ncol=3,frameon=False,loc='upper right',bbox_to_anchor=(.987,.91))
    save(fig,'cie_coefficients',True)

def sensitivity():
    a=index()
    b=index(grid=32)
    d=index('cross16',24,'full')
    fig,axs=plt.subplots(2,3,figsize=(14.3,8.45))
    fig.subplots_adjust(left=.083,right=.962,top=.814,bottom=.094,hspace=.53,wspace=.244)
    for k,(other,methods) in enumerate(((b,METHODS),(d,SHAPES))):
        for j,m in enumerate((METRICS[0],*METRICS[2:])):
            ax=axs[k,j]
            clean(ax)
            bounds=[]
            for name in methods:
                x=[float(a[c,name][m]) for c in CASES]
                y=[float(other[c,name][m]) for c in CASES]
                bounds.extend(x+y)
                idx=METHODS.index(name)
                ax.scatter(x,y,s=31 if k==0 else 42,marker=MARKERS[idx],edgecolors=COLORS[idx],
                     facecolors=COLORS[idx] if name in ('Shape-Port','Port-Wave') else 'none',
                     lw=.95,alpha=.88,zorder=3)
            top=max(.5,np.ceil(max(bounds)*4)/4)
            ax.plot([0,top],[0,top],ls='--',lw=1.0,color='#557386')
            ax.set(xlim=(0,top),ylim=(0,top))
            ax.set_box_aspect(.72)
            ax.set_title(('Contrast error','H1 scattering error','H2 scattering error')[j],loc='left',pad=8)
            ax.set_xlabel('24³ reference' if k==0 else '12³ inversion')
            ax.set_ylabel('32³ reference' if k==0 else '16³ refinement')
    fig.text(.083,.97,'How much does the grid change the result?',weight='bold',fontsize=16)
    fig.text(.962,.97,'SAME FORECASTS ABOVE    /    NEW TRAINING AUDITS BELOW',
             color=GREY,fontsize=9.6,weight='bold',ha='right')
    legend(fig,.949)
    fig.text(.083,.88,'a     Same 12³ forecast, scored against two independent fine-grid references',
             fontsize=11,color=DARK,weight='bold')
    fig.text(.083,.46,'b     Three structured methods refined on the 16³ Galerkin grid, scored against the original 24³ reference',
             fontsize=11,color=DARK,weight='bold')
    fig.text(.083,.01,'The dashed line denotes equality. Each marker represents one material condition and one method. Contrast uses a common 12³ sampling.',
             color=GREY,fontsize=9.3)
    save(fig,'grid_sensitivity',True)

if __name__=='__main__':
    if '--preview' in sys.argv:material('shell_e09',True)
    if '--materials' in sys.argv:
        for c in CASES:material(c)
    if '--summary' in sys.argv:
        score_map()
        convergence()
        ablations()
        classic()
        sensitivity()
