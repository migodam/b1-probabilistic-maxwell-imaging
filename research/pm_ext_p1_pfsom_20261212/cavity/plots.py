"""Vector-only spectral, paired-error and material plates."""
from common import HERE,CACHE,GEOS,METHODS,LABELS,endpoint,np,os,read_npz,threadpool_limits
from itertools import product
import csv
os.environ.setdefault('MPLCONFIGDIR',str(CACHE/'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

OUT = HERE/'figures'
INK,MUTE,TEAL,PALE = '#102f42','#4a6372','#007c78','#d3e0e5'
COLORS = ('#253f60','#cc672c','#6b5bad','#598ac5','#9a5268',TEAL,'#507961')
NAMES = ('Closed PEC cavity','Open half-space')
SPEC = ('Tilted ellipsoid','Offset unequal spheres','Eccentric shell','Crossed bars','Graded capsule','Three-lobed body')
cmap = LinearSegmentedColormap.from_list('contrast',[
    (0,'#0e2032'),(.075,'#174159'),(.16,'#16798a'),(.31,'#32b2a1'),
    (.50,'#addb83'),(.68,'#f0dd62'),(.85,'#ffb854'),(1.,'#fc714e')],N=256)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
                     'axes.labelcolor':INK,'axes.edgecolor':PALE,'xtick.color':MUTE,
                     'ytick.color':MUTE,'pdf.fonttype':42,'svg.fonttype':'none',
                     'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})


def header(fig,tag,title,sub):
    fig.text(.034,.955,tag,fontsize=9,weight='bold',color=TEAL)
    fig.text(.034,.897,title,fontsize=19,weight='bold')
    fig.text(.034,.854,sub,fontsize=10,color=MUTE)
    fig.add_artist(Line2D([.034,.966],[.827,.827],lw=1,color=PALE,transform=fig.transFigure))


def save(fig,name):
    fig.savefig(OUT/(name+'.svg'))
    fig.savefig(OUT/(name+'.pdf'))
    plt.close(fig)


def read(name):
    with (HERE/'evidence'/name).open(newline='') as f:
        return list(csv.DictReader(f))


def weak(rows):
    fig = plt.figure(figsize=(11.6,7.6))
    header(fig,'B   /   MATERIAL SUBSPACES     •     3.00 GHz     •     70 dB',
           'Weak-direction error in six paired targets',
           'Columns use different denominators. Dots are individual targets. Dark ticks mark the six-target median.')
    gs = fig.add_gridspec(2,2,left=.112,right=.924,top=.739,bottom=.109,hspace=.57,wspace=.34)
    keys = ('error_weak_over_truth','error_weak_pct_total')
    labels = ('Weak error energy / truth energy','Weak share of total error energy')
    for i,g in enumerate(GEOS):
        for j,key in enumerate(keys):
            ax = fig.add_subplot(gs[i,j])
            ax.grid(axis='x',color=PALE,lw=.6,zorder=0)
            for k,m in enumerate(METHODS):
                vals = np.array([float(r[key]) for r in rows if r['method']==m and r['geometry']==g])
                if not j: vals *= 100
                v = np.median(vals)
                ax.plot([vals.min(),vals.max()],[k,k],lw=1.4,c=COLORS[k],alpha=.45,zorder=2)
                ax.scatter(vals,k+np.array([-.11,.08,.00,-.08,.11,.02]),s=26,
                           color=COLORS[k],alpha=.83,edgecolor='white',linewidth=.6,zorder=3)
                ax.plot([v,v],[k-.32,k+.32],lw=2.2,c=INK,zorder=4)
                ax.text(1.018,k,f'{v:4.1f}%',ha='left',va='center',transform=ax.get_yaxis_transform(),
                        fontsize=8.8,color=COLORS[k],weight='bold')
            ax.set_ylim(6.6,-.6)
            ax.set_yticks(range(len(METHODS)),LABELS)
            ax.set_xlim(0,100)
            ax.set_xticks(np.arange(0,101,20),[f'{v}%' for v in range(0,101,20)])
            ax.tick_params(axis='both',length=0,pad=5,labelsize=8.8)
            ax.spines[['left','bottom']].set_visible(False)
            ax.text(0,1.22,NAMES[i].upper(),ha='left',color=TEAL,weight='bold',fontsize=8.4,transform=ax.transAxes)
            ax.text(0,1.08,labels[j],ha='left',weight='bold',fontsize=10,transform=ax.transAxes)
    fig.text(.034,.027,'Truth-anchor projection   /   Real material Jacobian   /   216 voxels   /   156 nonzero modes   /   20 switch codes',
             color=MUTE,fontsize=8.5)
    save(fig,'weak_energy')


def spectrum():
    fig = plt.figure(figsize=(11.6,5.8))
    header(fig,'B   /   CURRENT COORDINATES     •     4 ACTIVE + 8 SWITCHED',
           'What survives after profiling the active block?',
           'Matched-wave reference at the common starting material. All singular values use the leading joint gain as reference.')
    gs = fig.add_gridspec(1,2,left=.083,right=.965,top=.685,bottom=.194,wspace=.235)
    for i,g in enumerate(GEOS):
        ax=fig.add_subplot(gs[i])
        s=read_npz(CACHE/'spectra'/f'{g}__common__initial_nominal.npz')
        ref=s['all20_s'][0]
        ax.axhline(.01,ls=(0,(3,3)),lw=1,color='#a36b43')
        ax.text(79,.012,'1% cutoff',fontsize=8,color='#9e5a28',ha='right',va='bottom')
        for c,lab,k,mark in ((INK,'Joint','s','o'),('#6b5bad','A only','sA','s'),(TEAL,'B after A','sB','^')):
            y=s['all20_'+k]/ref
            y=y[y>1.e-10]
            ax.plot(np.arange(1,len(y)+1),y,c=c,lw=1.65,label=f'{lab}   {np.count_nonzero(y>=.01)} / {len(y)}',
                    marker=mark,ms=3,markevery=5)
        ax.set_yscale('log')
        ax.set_xlim(0,80)
        ax.set_ylim(1.e-6,1.6)
        ax.set_xticks(np.arange(0,81,10))
        ax.grid(axis='y',color=PALE,lw=.6,which='major')
        ax.set_xlabel('Complex singular direction index')
        if i==0: ax.set_ylabel('Gain relative to joint maximum')
        ax.legend(frameon=False,loc='lower left',fontsize=8.6,handlelength=1.7)
        ax.set_title(NAMES[i],loc='left',fontweight='bold',fontsize=11,pad=11)
    fig.text(.034,.044,'Legend counts above the common cutoff / numerical rank. A and profiled B counts use separate spectra and need not add to the joint count.',
             color=MUTE,fontsize=8.4)
    save(fig,'current_rank')


def draw_volume(ax,x):
    # Visible faces from (1,-1,1). Orthographic rays through the voxel grid.
    keep = x>=.35
    camera = np.array([1,-1,1])
    proj = np.stack((np.array([1,1,0])/np.sqrt(2),np.array([-1,1,2])/np.sqrt(6)),axis=1)
    tile = np.array([[0,0],[1,0],[1,1],[0,1]])
    floor = np.c_[tile*6,np.zeros(4)]-3
    ax.fill(*(floor@proj).T,facecolor='#eaf1f3',edgecolor='#d0dfe2',lw=.5,zorder=0)
    faces,depths,colors = [],[],[]
    pad = np.pad(keep,1)
    for d,col in enumerate(('#18786f','#41a591','#93ceae')):
        st=[slice(1,-1)]*3
        st[d]=slice(2,None) if camera[d]>0 else slice(0,-2)
        active = np.argwhere(keep & ~pad[tuple(st)])
        if not len(active): continue
        corner = np.zeros((4,3))
        corner[:,d] = int(camera[d]>0)
        corner[:,np.arange(3)!=d]=tile
        faces.extend((active[:,None,:]+corner-3.)@proj)
        depths.extend(active@camera)
        colors += [col]*len(active)
    if faces:
        order = np.argsort(depths,kind='stable')
        ax.add_collection(PolyCollection(np.array(faces)[order],facecolors=np.array(colors)[order],
                                        edgecolors='#edf8f7',linewidths=.22))
    else:
        ax.text(0,0,'Empty',ha='center',va='center',color=MUTE,fontsize=8)
    ax.set(xlim=(-4.95,4.95),ylim=(-5,5),aspect='equal')
    ax.set_axis_off()


def atlas_page(g,idx,rows):
    geo = NAMES[GEOS.index(g)]
    obj = f'pmpc09_3d_{idx+1:02}'
    fig = plt.figure(figsize=(12.4,8.0))
    header(fig,f'B   /   {geo.upper()}     •     TARGET {idx+1:02}     •     70 dB',
           SPEC[idx],'Shared 6³ grid and contrast scale. All three sections pass through cell 4 of 6 on their normal axis. Volumes show χ ≥ 0.35.')
    gs = fig.add_gridspec(4,8,left=.104,right=.974,top=.762,bottom=.165,hspace=.08,wspace=.10)
    arrays = [read_npz(endpoint(g,idx,m,'scored')) for m in METHODS]
    all_x = [arrays[0]['truth']]+[z['x'] for z in arrays]
    for j,(lab,x) in enumerate(zip(('Reference',*LABELS),all_x,strict=True)):
        x = x.reshape(6,6,6)
        for i,plane in enumerate((x[:,:,3].T,x[:,3,:].T,x[3,:,:].T,None)):
            ax = fig.add_subplot(gs[i,j])
            if i==3:
                draw_volume(ax,x)
            else:
                ax.pcolormesh(plane,vmin=0,vmax=4,cmap=cmap,edgecolors='face',linewidth=.08)
                ax.set_aspect('equal')
                ax.set_axis_off()
            if i==0:
                ax.set_title(lab,color=(INK,*COLORS)[j],fontsize=10.2,fontweight='bold',pad=7)
            if j==0:
                y = ax.get_position().y0+.5*ax.get_position().height
                fig.text(.088,y,('XY','XZ','YZ','Volume')[i],ha='right',va='center',
                         color=MUTE,fontsize=9,weight='bold')
        u = gs[3,j].get_position(fig)
        center=(u.x0+u.x1)/2
        if j==0:
            first,second='Rel-L2','IoU'
        else:
            r=next(r for r in rows if r['geometry']==g and r['object']==obj and r['method']==METHODS[j-1])
            first,second=f"{float(r['rel_l2']):.3f}",f"{float(r['iou']):.3f}"
        fig.text(center,.137,first,fontsize=9,ha='center',color=INK,weight='bold')
        fig.text(center,.112,second,fontsize=9,ha='center',color=MUTE)
    bar=fig.add_axes([.113,.049,.27,.013])
    bar.pcolormesh(np.linspace(0,4,129),[0,1],np.linspace(0,4,128)[None,:],cmap=cmap,edgecolors='face',lw=.1)
    bar.set_yticks([])
    bar.set_xticks(range(5))
    bar.tick_params(which='both',length=0,labelsize=8)
    bar.spines[:].set_visible(False)
    fig.text(.396,.05,'Real contrast χ',color=MUTE,fontsize=8)
    fig.text(.969,.05,'3.00 GHz   /   4 active ports   /   20 codes   /   12 s acquisition   /   12 s inversion cap',
             color=MUTE,fontsize=8.4,ha='right')
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    rows = read('by_object.csv')
    weak(rows)
    spectrum()
    with PdfPages(OUT/'material_atlas.pdf') as pdf:
        for geo,idx in product(GEOS,range(6)):
            fig = atlas_page(geo,idx,rows)
            pdf.savefig(fig)
            fig.savefig(OUT/f'{geo}_{idx+1:02}.svg')
            plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
