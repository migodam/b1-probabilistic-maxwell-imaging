"""Vector atlas and weak-direction phase trajectories for sealed fits."""
from common import HERE,CACHE,GEOS,np,os,Path,threadpool_limits
from argparse import ArgumentParser
from itertools import product
from collections import defaultdict
import csv
os.environ.setdefault('MPLCONFIGDIR',str(CACHE/'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

INK,MUTE,TEAL,PALE = '#102f42','#4a6372','#007c78','#d3e0e5'
GEO = {'closed_modal':'Closed PEC cavity','near':'Open half-space'}
SPEC = ('Tilted ellipsoid','Offset unequal spheres','Eccentric shell','Crossed bars','Graded capsule','Three-lobed body')
STYLE = {'dbim':('DBIM-LM','#253f60','o'), 'exact':('Exact GN','#6b5bad','s'),
         'profile':('Profile',TEAL,'D'), 'polar':('Polar','#c5612c','^'),
         'split':('Split',TEAL,'D'), 'flip':('Flip','#a24668','^'),
         'isotropic':('Isotropic','#c5612c','P'), 'matched':('Matched','#598ac5','v'),
         'edge':('Edge','#a24668','^'), 'avg':('Average','#c5612c','P'),
         'air':('Matched (air)','#598ac5','v'), 'root':('Root',TEAL,'D')}
COLORS = (TEAL,'#a24668','#5f83bf','#c5612c','#6b5bad','#648339','#7a5c48','#55747e','#ad7e0b')
MARKERS = ('D','^','P','v','h','s','X','<','>')
CMAP = LinearSegmentedColormap.from_list('contrast',[
    (0,'#0e2032'),(.075,'#174159'),(.16,'#16798a'),(.31,'#32b2a1'),
    (.50,'#addb83'),(.68,'#f0dd62'),(.85,'#ffb854'),(1.,'#fc714e')],N=256)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
                     'axes.labelcolor':INK,'axes.edgecolor':PALE,'xtick.color':MUTE,
                     'ytick.color':MUTE,'pdf.fonttype':42,'svg.fonttype':'none',
                     'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})


def read(folder,name):
    with (folder/name).open(newline='') as src:
        return list(csv.DictReader(src))


def key(row):
    return row['geometry'],int(row['object'][-2:])-1,row['method']


def styles(methods):
    result = {m:STYLE[m] for m in methods if m in STYLE}
    for m in methods:
        if m in result: continue
        name = m.replace('_',' ').replace('-',' ').capitalize()
        used = {s[1] for s in result.values()}
        i = next((j for j,c in enumerate(COLORS) if c not in used),len(result)%len(COLORS))
        result[m] = name,COLORS[i],MARKERS[i]
    return result


def header(fig,tag,title,sub):
    fig.text(.036,.955,tag,fontsize=9.4,weight='bold',color=TEAL)
    fig.text(.036,.898,title,fontsize=19.5,weight='bold')
    fig.text(.036,.857,sub,fontsize=10,color=MUTE)
    fig.add_artist(Line2D([.036,.964],[.831,.831],lw=1,color=PALE,transform=fig.transFigure))


def paths_for(trace):
    groups = defaultdict(list)
    for r in trace:
        if r['in_budget']=='True' and r['endpoint_only']=='False': groups[key(r)].append(r)
    out = {}
    for k,rows in groups.items():
        # Physical proposals that have actually improved the paid objective.
        # Native TRF saves the running-best materials only. Other methods also
        # save rejected trials. Do not replace a missing trial with a new fit.
        path = []
        cost = np.inf
        for t in sorted(rows,key=lambda r:int(r['step'])):
            if float(t['objective'])<cost or t['selected']=='True':
                path.append([float(t[a]) for a in ('step','elapsed','error_detectable_over_truth',
                                                   'error_weak_over_truth','physical_train_sigmas')])
                cost = float(t['objective'])
            if t['selected']=='True': break
        assert t['selected']=='True' and path[0][0]==0,k
        out[k] = np.asarray(path)
    return out


def cohort(paths, col):
    # Pointwise medians at shared physical-evaluation counts or elapsed times.
    # For an early finish, retain the last legally selectable candidate.
    grid = np.unique(np.concatenate([p[:,col] for p in paths]))
    grid = grid[grid>=max(p[0,col] for p in paths)]
    curves = np.stack([p[np.searchsorted(p[:,col],grid,side='right')-1] for p in paths])
    med = np.median(curves,axis=0)
    med[:,col] = grid
    return med


def log_ticks(ax,axis,span):
    tick = ax.xaxis if axis=='x' else ax.yaxis
    tick.set_major_locator(LogLocator(base=10,subs=[1,2,5] if span<230 else [1,3],numticks=20))
    tick.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.4g}'))
    tick.set_minor_formatter(NullFormatter())


def phase(loop,arms,style,paths,idx=None):
    fig = plt.figure(figsize=(11.75,8.25))
    units = 'Six paired materials' if idx is None else f'Target {idx+1:02}   /   {SPEC[idx]}'
    header(fig,f'B   /   {loop}     •     3.00 GHz     •     70 dB     •     {units.upper()}',
           'Weak-direction error during inversion',
           ('At each evaluation count or elapsed time, take separate medians over the six current best estimates.'
            if idx is None else 'Each path follows the best available estimate. Filled symbols mark the selected endpoint.'))
    gs = fig.add_gridspec(2,2,left=.098,right=.967,top=.718,bottom=.132,hspace=.60,wspace=.238)
    legends = []
    for m in arms:
        label,color,marker = style[m]
        legends.append(Line2D([],[],color=color,marker=marker,label=label,lw=1.65,
                              markeredgecolor='white',markeredgewidth=.7,ms=7))
    legends.append(Line2D([],[],color=MUTE,marker='o',markerfacecolor='white',lw=0,label='First available',ms=6))
    fig.legend(handles=legends,loc='center',bbox_to_anchor=(.5,.797),frameon=False,
               ncols=len(legends),columnspacing=1.9,handlelength=2.0,fontsize=9.1)
    for i,g in enumerate(GEOS):
        left,right = [fig.add_subplot(gs[i,j]) for j in range(2)]
        corpus = {m:[paths[g,j,m] for j in range(6) if idx is None or j==idx] for m in arms}
        tmax = max(curve[-1,1] for paths_m in corpus.values() for curve in paths_m)
        tmin = min(max(curve[0,1] for curve in paths_m) for paths_m in corpus.values())
        for j,ax in enumerate((left,right)):
            ax.grid(color='#dce7ea',which='major',lw=.65,axis='both',zorder=0)
            ax.set_yscale('log')
            ax.set_axisbelow(True)
            ax.tick_params(which='both',length=0,pad=4,labelsize=8.3)
            ax.set_title(GEO[g]+('   /   Phase path' if not j else '   /   Elapsed time'),
                         fontsize=10.4,fontweight='bold',loc='left',pad=9)
        left.set_xscale('log')
        left.set_xlabel('Detectable error energy / truth energy',labelpad=5)
        left.set_ylabel('Weak error energy / truth energy',labelpad=7)
        right.set_xlabel('Elapsed inversion time (s)',labelpad=5)
        right.set_xscale('log')
        right.set_xlim(tmin*.87,tmax*1.19)
        log_ticks(right,'x',tmax/tmin)
        for k,m in enumerate(arms):
            _,color,mark = style[m]
            phase_xy = cohort(corpus[m],0)
            time_xy = cohort(corpus[m],1)
            left.plot(phase_xy[:,2],phase_xy[:,3],c=color,lw=1.6,alpha=.9,
                      marker='.',ms=3.7,zorder=3)
            right.step(time_xy[:,1],time_xy[:,3],where='post',lw=1.55,color=color,alpha=.94,zorder=3)
            if time_xy[-1,1]<tmax:
                right.plot([time_xy[-1,1],tmax],[time_xy[-1,3]]*2,c=color,lw=1,
                           ls=(0,(2,2.5)),alpha=.8,zorder=2)
            for ax,xy,col in ((left,phase_xy,2),(right,time_xy,1)):
                ax.scatter(xy[0,col],xy[0,3],s=30,facecolor='white',edgecolor=MUTE,lw=1.15,zorder=5)
                ax.scatter(xy[-1,col],xy[-1,3],s=60,marker=mark,facecolor=color,
                           edgecolor='white',lw=.82,zorder=6)
        if idx is None and i==0:
            for ax in (left,right):
                ax.axhline(.1628,color='#8a7661',ls=(0,(3,3)),lw=1,zorder=1)
        lo = min(left.get_ylim()[0],right.get_ylim()[0])
        hi = max(left.get_ylim()[1],right.get_ylim()[1])
        left.margins(x=.095)
        a,b = left.get_xlim()
        log_ticks(left,'x',b/a)
        for ax in (left,right):
            ax.set_ylim(lo*.93,hi*1.08)
            log_ticks(ax,'y',hi/lo)
    text1 = 'Brown dashes show the earlier P1 closed-cavity median of 0.1628. ' if idx is None else ''
    fig.text(.036,.056,text1+'Dotted tails retain the last selected estimates.',fontsize=8.6,color=MUTE)
    fig.text(.036,.030,'Every projection uses the sealed truth-anchor Jacobian. Only the penalized training objective selects a material estimate.',
             fontsize=8.6,color=MUTE)
    return fig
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


def atlas(loop,g,idx,arms,style,rows):
    n = 1+len(arms)
    fig = plt.figure(figsize=(max(10.9,n*1.47+1.25),8.9))
    header(fig,f'B   /   {loop}     •     {GEO[g].upper()}     •     TARGET {idx+1:02}     •     70 dB',
           SPEC[idx], 'Sections pass through cell 4 of 6 along each normal. All views use one contrast scale. Volumes show χ ≥ 0.35.')
    gs = fig.add_gridspec(4,n,left=.087,right=.967,top=.770,bottom=.225,hspace=.062,wspace=.1)
    series = []
    for m in arms:
        r = rows[g,idx,m]
        with np.load(CACHE/loop/'scored'/Path(r['source']).name,allow_pickle=False) as z:
            if not series: series.append((z['truth'],None))
            series.append((z['x'],m))
    for j,(x,m) in enumerate(series):
        label,col,_ = ('Reference',INK,'') if j==0 else style[m]
        x = x.reshape(6,6,6)
        for i,plane in enumerate((x[:,:,3].T,x[:,3,:].T,x[3,:,:].T,None)):
            ax = fig.add_subplot(gs[i,j])
            if plane is None:
                draw_volume(ax,x)
            else:
                ax.add_patch(Rectangle((0,0),6,6,facecolor=CMAP(0.),edgecolor='none',zorder=-1))
                ax.pcolormesh(plane,vmin=0,vmax=4,cmap=CMAP,edgecolors='face',linewidth=.35)
                ax.set_aspect('equal')
                ax.set_axis_off()
            if i==0:
                ax.set_title(label,color=col,fontsize=min(10.6,146./max(1,len(label))),weight='bold',pad=7)
            if j==0:
                y = ax.get_position().y0+.5*ax.get_position().height
                fig.text(.077,y,('XY','XZ','YZ','Volume')[i],ha='right',va='center',
                         color=MUTE,fontsize=9,weight='bold')
        u = gs[3,j].get_position(fig)
        center=(u.x0+u.x1)/2
        if j==0:
            lines = ['Rel-L2','Weak energy','IoU','H1','H2']
        else:
            r=rows[g,idx,m]
            lines=[f"{float(r[key]):.4f}" for key in ('rel_l2','error_weak_over_truth','iou')]
            lines.extend(f"{float(r[key]):.2%}" for key in ('h1_clean_norm','h2_clean_norm'))
        for i,text in enumerate(lines):
            fig.text(center,.197-.024*i,text,fontsize=9,ha='center',color=col if i==1 else INK,
                     weight='bold' if i==1 else 'normal')
    fig.add_artist(Line2D([.087,.967],[.222,.222],lw=1,color=PALE,transform=fig.transFigure))
    bar=fig.add_axes([.097,.051,.23,.012])
    bar.pcolormesh(np.linspace(0,4,129),[0,1],np.linspace(0,4,128)[None,:],
                   cmap=CMAP,edgecolors='face',lw=.48)
    bar.set_yticks([])
    bar.set_xticks(range(5))
    bar.tick_params(which='both',length=0,labelsize=8)
    bar.spines[:].set_visible(False)
    fig.text(.34,.051,'Real contrast χ',color=MUTE,fontsize=8.2)
    fig.text(.967,.056,'Weak energy divided by truth energy. H1 and H2 use clean scattered-wave norms.',
             color=MUTE,fontsize=8.2,ha='right')
    return fig


def build(loop,phase_only,atlas_methods):
    assert Path(loop).name==loop and loop not in ('','.','..')
    folder = HERE/'evidence'/loop
    out = HERE/'figures'/loop
    out.mkdir(exist_ok=True,parents=True)
    rows = {key(r):r for r in read(folder,'by_object.csv')}
    arms = list(dict.fromkeys(k[-1] for k in rows))
    atlas_methods = atlas_methods or arms
    assert set(atlas_methods)<=set(arms)
    style = styles(arms)
    paths = paths_for(read(folder,'trace.csv'))
    assert set(rows)==set(paths)
    fig = phase(loop,arms,style,paths)
    fig.savefig(out/'phase.svg')
    fig.savefig(out/'phase.pdf')
    plt.close(fig)
    if phase_only:
        print(out/'phase.svg',flush=True)
        return
    with PdfPages(out/'phase_atlas.pdf') as pdf:
        for idx in range(6):
            fig = phase(loop,arms,style,paths,idx)
            pdf.savefig(fig)
            plt.close(fig)
    with PdfPages(out/'material_atlas.pdf') as pdf:
        for g,idx in product(GEOS,range(6)):
            fig = atlas(loop,g,idx,atlas_methods,style,rows)
            pdf.savefig(fig)
            fig.savefig(out/f'{g}_{idx+1:02}.svg')
            plt.close(fig)
    print(out,flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--loop',nargs='+',required=True)
    p.add_argument('--phase-only',action='store_true')
    p.add_argument('--atlas-methods',nargs='+')
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for loop in args.loop: build(loop,args.phase_only,args.atlas_methods)
