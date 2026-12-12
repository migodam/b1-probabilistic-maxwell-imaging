"""Vector-only panels for B2. No interpolation or object selection."""
import os
from pathlib import Path
from b_replay import table,arrays,BASE,ARMS,PRIMARY,HERE
os.environ.setdefault('MPLCONFIGDIR',str(HERE.parents[2]/'.artifacts'/HERE.parent.name/'b/mpl'))
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator,LogLocator
from xml.etree import ElementTree as ET
INK='#132f43'
MUTED='#50677a'
CLOUD='#dce5ec'
GRAY='#82919b'
GREEN='#007360'
BRICK='#af4b2d'
BLUE='#1c6491'
VIOLET='#664c8d'
PLOT=('v8','delay','delay8','nominal','forced','guard','adaptive')
LABEL=['V8','Wave delay','Design delay','Nominal','Forced','Guard','Adaptive']
C=[BRICK,'#987246',BLUE,GRAY,VIOLET,'#268983',GREEN]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.titleweight':'bold',
  'axes.linewidth':.65,'axes.titlecolor':INK,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':CLOUD,
  'axes.spines.top':False,'axes.spines.right':False,'xtick.color':MUTED,'ytick.color':MUTED,
  'xtick.major.size':3,'ytick.major.size':3,'axes.axisbelow':True,'svg.fonttype':'none',
  'svg.hashsalt':'pm_b_v2_20261212','savefig.facecolor':'white'})
rows=[r for r in table('b_objects.csv') if r['budget']=='work45']
a=arrays()
keys={key:i for i,key in enumerate(a['key'])}
def save(fig,name):
    output=BASE/(name+'.svg')
    fig.savefig(output,metadata={'Date':None})
    node=ET.parse(output).getroot()
    assert not any(q.tag.endswith('image') for q in node.iter())
    if os.getenv('B2_PREVIEW'):
        directory=Path(os.environ['B2_PREVIEW'])
        directory.mkdir(exist_ok=True,parents=True)
        fig.savefig(directory/(name+'.png'),dpi=120)
    plt.close(fig)

def block(arm,scene,freq):
    ll=sorted([r for r in rows if r['scene']==scene and int(r['nfreq'])==freq and r['arm']==arm],key=lambda r:int(r['i']))
    assert len(ll)==6
    return ll

def values(arm,scene,freq,key):
    return np.array([float(r[key]) for r in block(arm,scene,freq)])

def summary():
    fig,axes=plt.subplots(2,3,figsize=(11.5,7.6))
    fig.subplots_adjust(left=.135,right=.978,bottom=.087,top=.805,hspace=.49,wspace=.23)
    fig.text(.022,.952,'B2     |     Material and independent port waves',size=15,weight='bold')
    fig.text(.022,.914,'75 dB closed cavity    /    16× anchor averaging    /    20 codes    /    6 paired materials    /    Up to 45 evaluations',size=9,color=MUTED)
    for i,((scene,F),title) in enumerate(zip([('legacy',1),('shared',3)],[
       'A     Original 3.00 GHz     ·     Independent contact errors',
       'B     Three frequencies     ·     Shared port delays'])):
        fig.text(.022,.856-i*.42,title,weight='bold',size=10,color=INK)
        for j,(col,headline) in enumerate(zip(PRIMARY,['Material   ·   6³ relative L2','H1   ·   New station / σ','H2   ·   3.36 GHz / σ'])):
            ax=axes[i,j]
            ax.set_title(headline,loc='left',pad=9)
            ax.set_yticks(np.arange(len(PLOT)),LABEL if j==0 else ['']*len(PLOT))
            xmax=0.
            for k,arm in enumerate(PLOT):
                x=values(arm,scene,F,col)
                d=np.median(x)
                xmax=max(xmax,max(x))
                q1,q3=np.percentile(x,[25,75])
                ax.plot([q1,q3],[k,k],color=C[k],lw=2.5,solid_capstyle='round')
                ax.scatter(x,k+np.linspace(-.13,.13,len(x)),s=16,facecolors='none',edgecolors=C[k],lw=.8,zorder=3)
                ax.scatter(d,k,s=33,marker='D',facecolor=C[k],edgecolor='white',lw=.6,zorder=4)
                ax.text(1.005,k,f'{d:.3f}' if j==0 else f'{d:.2f}',ha='right',va='center',color=C[k],
                        transform=ax.get_yaxis_transform(),weight='bold' if arm in ('adaptive','v8') else 'regular',size=8.1)
            ax.set_ylim(6.5,-.5)
            ax.set_xlim(0,max(.56 if j==0 else 0.,xmax)*1.24)
            if j==0:ax.axvline(.513,ls='--',lw=1,color=MUTED)
            ax.tick_params(axis='y',length=0,pad=7)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis='x',lw=.45,color=CLOUD)
            if j==0:
                for y in (0,6):
                    ax.get_yticklabels()[y].set_color(C[y])
                    ax.get_yticklabels()[y].set_weight('bold')
    fig.text(.022,.022,'Open circles show individual materials. Diamonds and labels give medians. Lines enclose the middle 50%. The dashed mark is 0.513.',size=8.6,color=MUTED)
    save(fig,'b_effects')

def risks():
    fig,axes=plt.subplots(1,3,figsize=(11.5,5.4))
    fig.subplots_adjust(left=.134,right=.984,top=.69,bottom=.19,wspace=.12)
    fig.text(.022,.924,'B2     |     Squared loss relative to V8',weight='bold',size=15)
    fig.text(.022,.863,'Each entry divides the sum of six squared errors by that of V8 under the same observation contract.',size=9.5,color=MUTED)
    contracts=[(s,F) for s in ['legacy','shared','exact'] for F in [1,3]]
    norm=colors.TwoSlopeNorm(vmin=-1.,vcenter=0.,vmax=1.)
    cmap=colors.LinearSegmentedColormap.from_list('b2risk',['#247970','#ecf6f2','#fafafa','#fae9df','#a74628'])
    for j,(key,title) in enumerate(zip(PRIMARY,['Material   ·   6³','H1   ·   New station','H2   ·   3.36 GHz'])):
        ax=axes[j]
        ax.set_title(title,pad=39)
        z=np.array([[np.sum(values(arm,scene,F,key)**2)/np.sum(values('v8',scene,F,key)**2)
                       for scene,F in contracts] for arm in PLOT[1:]])
        zz=np.clip(np.log2(z),-1.,1.)
        ax.pcolormesh(np.arange(7),np.arange(len(PLOT)),zz,cmap=cmap,norm=norm,edgecolors='white',linewidth=.8)
        for (i,k),v in np.ndenumerate(z):
            ax.text(k+.5,i+.5,f'{v:.2f}',ha='center',va='center',size=8.6,
                color='white' if abs(zz[i,k])>.78 else INK,weight='bold' if i==5 else 'regular')
        ax.set_ylim(len(PLOT)-1,0)
        ax.set_xticks(np.arange(6)+.5,['1f','3f']*3)
        ax.set_yticks(np.arange(6)+.5,LABEL[1:] if j==0 else ['']*6)
        for p in ax.spines.values():p.set_visible(False)
        ax.tick_params(length=0)
        for x,label in zip((1,3,5),('Contact','Delay','Exact')):
            ax.text(x,1.045,label,transform=ax.get_xaxis_transform(),color=MUTED,ha='center',size=8.6)
        for x in (2,4):ax.axvline(x,color=CLOUD,lw=1.8)
    fig.text(.022,.102,'1f = 3.00 GHz    /    3f = 3.00, 2.94 and 3.06 GHz    /    Exact retains thermal noise and grid error.',size=9,color=MUTED)
    fig.text(.022,.044,'Green means lower loss. Red means higher loss. Color saturates below 0.5 and above 2.0.',size=8.8,color=MUTED)
    save(fig,'b_risk')

def diagnostic():
    diag=table('b_geometry.csv')
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.9))
    fig.subplots_adjust(left=.085,right=.98,top=.70,bottom=.23,wspace=.33)
    fig.text(.022,.916,'B2     |     What the target waves can identify',size=15,weight='bold')
    fig.text(.022,.852,'Initial material 0.12    /    SVD threshold 10⁻⁹    /    One delay per hidden port    /    Six paired observations per condition',size=9,color=MUTED)
    for j,(ax,key,heading) in enumerate(zip(axes,['orthogonal_retention','tau_min','df_delay'],
                          ['Projected energy fraction','Weakest scaled singular value','Effective delay parameters'])):
        ax.set_title(heading,loc='left',pad=12)
        ax.set_yscale('log')
        for k,(scene,name,hue) in enumerate([('legacy','Contact',BRICK),('shared','Delay',BLUE),('exact','Exact',GREEN)]):
            for F in [1,3]:
                b=sorted((r for r in diag if r['scene']==scene and int(r['nfreq'])==F),key=lambda r:int(r['i']))
                x=k*2.6+(F==3)
                y=np.array([float(r[key]) for r in b])
                ax.scatter(x+np.linspace(-.09,.09,6),y,facecolor='none',edgecolors=hue,s=22,lw=.9,zorder=3)
                ax.plot([x-.2,x+.2],[np.median(y)]*2,color=hue,lw=2)
                if F==3:
                    for i,(u,v) in enumerate(zip(y0,y)):
                        delta=np.linspace(-.09,.09,6)[i]
                        ax.plot(np.array([x-1,x])+delta,[u,v],c=hue,lw=.6,alpha=.35)
                y0=y
            ax.text(k*2.6+.5,-.195,name,ha='center',transform=ax.get_xaxis_transform(),color=hue,weight='bold',size=9)
        ax.set_xticks([0,1,2.6,3.6,5.2,6.2],['1f','3f']*3)
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
        ax.grid(axis='y',lw=.45,color=CLOUD)
    fig.text(.022,.035,'Points mark the same six materials. Horizontal ticks are medians. The singular values use the fitted real-axis noise scale and prior delay SD.',size=8.5,color=MUTED)
    save(fig,'b_identifiability')

def material(scene,F):
    if scene=='grids':
        groups=['Generating grid   ·   12³','Scoring grid   ·   6³']
        cols=['truth_fine','truth']
        note='Generating labels and scoring labels'
    else:
        groups=['Scoring grid   ·   6³','V8','Design delay   ·   8','Adaptive']
        cols=['truth','v8','delay8','adaptive']
        note='Original 3.00 GHz    /    Independent contact errors' if scene=='legacy' else 'Three frequencies    /    Shared port delays'
    count=len(groups);wid=1.0+4.04*count
    fig=plt.figure(figsize=(wid,8.0))
    fig.text(.02,.949,'B2     |     '+note,weight='bold',size=13.)
    fig.text(.02,.908,'Three central planes and occupied voxels. Fixed contrast scale, no interpolation.',size=9.4,color=MUTED)
    gs=fig.add_gridspec(6,count*4,bottom=.106,top=.815,left=.6/wid,right=1-.19/wid,wspace=.1,hspace=.07)
    cm=mpl.colormaps['viridis']
    norm=colors.Normalize(vmin=0,vmax=4)
    for k,(header,arm) in enumerate(zip(groups,cols)):
        if arm in ('truth','truth_fine'):sources=a[arm]
        else:sources=[a['x'][keys[r['key']]] for r in block(arm,scene,F)]
        for i,x in enumerate(sources):
            n=len(x)
            ix=n//2
            for j,plane in enumerate([x[:,:,ix],x[:,ix,:],x[ix,:,:],None]):
                ax=fig.add_subplot(gs[i,k*4+j],projection='3d' if j==3 else None)
                if j<3:
                    ax.pcolormesh(plane.T,cmap=cm,norm=norm,linewidth=0,antialiased=False)
                    ax.set_aspect('equal')
                    ax.set_xticks([]);ax.set_yticks([])
                    for edge in ax.spines.values():edge.set_visible(False)
                else:
                    ax.voxels(x>=.35,facecolors=cm(norm(x)),edgecolors='#122d41',linewidth=.18,shade=False)
                    ax.view_init(elev=25,azim=-47)
                    ax.set_proj_type('ortho')
                    ax.set_box_aspect((1,1,1),zoom=1.26)
                    ax.set(xlim=(0,n),ylim=(0,n),zlim=(0,n))
                    ax.set_axis_off()
                box=gs[i,k*4+j].get_position(fig)
                if i==0:
                    fig.text(box.x0+box.width*.5,.833,('XY','XZ','YZ','3D')[j],ha='center',size=8.4,color=MUTED)
                    if j==0:
                        upper_right=gs[i,k*4+3].get_position(fig).x1
                        fig.text((box.x0+upper_right)/2,.867,header,weight='bold',size=10,ha='center',color=INK)
                if j==k==0:
                    fig.text(.31/wid,box.y0+box.height/2,f'{i+1:02d}',size=10.5,ha='center',va='center',weight='bold')
            if k and i==0:
                boundary=gs[i,k*4].get_position(fig).x0
                fig.add_artist(Line2D([boundary-.04/wid]*2,[.1,.888],lw=.6,transform=fig.transFigure,color=CLOUD))
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.085,.058,.25,.017]),orientation='horizontal',ticks=[0,1,2,3,4])
    cb.outline.set_visible(False)
    if cb.solids is not None:cb.solids.set_rasterized(False)
    fig.text(.378,.056,'3D threshold ≥ 0.35    /    Slice index n/2, zero-based',color=MUTED,size=8.6)
    save(fig,'b_material_'+scene)

if __name__=='__main__':
    summary()
    risks()
    diagnostic()
    for scene,F in [('legacy',1),('shared',3),('grids',1)]:material(scene,F)
