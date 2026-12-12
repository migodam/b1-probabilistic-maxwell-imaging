"""Vector plates for 12³ estimates and the 24³ independent reference."""
from itertools import product
from pathlib import Path
import argparse
import csv
import os

from baseline_a import HERE, SOURCE, OUT, TARGETS, NOISE, CAP, ARCHIVE
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl'))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from forecast_a import verified
from figures import plane_indices

FG = HERE/'figs'
EVIDENCE = HERE/'evidence'
INK, MUTED, PALE = '#102F42','#496574','#CCDADF'
TEAL, OCHRE = '#007c78','#B05218'
TARGET = dict(zip(TARGETS,('Four cubes','Eccentric\ncore–shell','Hollow cube',
                           'Two cubes','Crossed bars','Graded shell')))
METHOD = {'truth':'Reference','pm_one_stage':'DBIM–LM','vvna_passive_cov':'Passive + Fisher',
          'som':'SOM','tsom':'FFT-TSOM','pf':'PF-SOM','pf_dbim':'PF → DBIM','hybrid':'PF → DBIM'}
COLOR = {'truth':INK,'pm_one_stage':'#253f60','vvna_passive_cov':'#cc672c',
         'som':'#6b5bad','tsom':'#598ac5','pf':TEAL}
MAP = LinearSegmentedColormap.from_list('contrast', [
    (0,'#0E2032'),(.0545,'#174159'),(.16,'#16798A'),(.31,'#32B2A1'),
    (.50,'#ADDB83'),(.68,'#F0DD62'),(.85,'#FFB854'),(1.,'#FC714E')],N=256)
NORM = Normalize(0,5.5)
CUT = {'eccentric_core_shell','hollow_cube','graded_shell'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
                     'axes.labelcolor':INK,'axes.edgecolor':PALE,'xtick.color':MUTED,
                     'ytick.color':MUTED,'pdf.fonttype':42,'svg.fonttype':'none',
                     'savefig.facecolor':'white'})


def save(fig,slug,svg=False):
    fig.savefig(FG/f'{slug}.pdf')
    if svg:
        fig.savefig(FG/f'{slug}.svg')
    fig.savefig(FG/f'{slug}.png',dpi=145)
    plt.close(fig)


def heading(fig,tag,main,sub):
    fig.text(.025,.966,tag,fontsize=9,color=TEAL,weight='bold',va='center')
    fig.text(.025,.918,main,fontsize=20,weight='bold',va='center')
    fig.text(.025,.873,sub,fontsize=10,color=MUTED,va='center')
    fig.add_artist(Line2D([.025,.975],[.846,.846],lw=1,color=PALE,transform=fig.transFigure))


def cubical_projection(panel,x,cut):
    """Visible faces of thresholded cells in exact parallel projection.

    Coordinates are measured from the cube centre, with camera at (1,-1,1).
    Sorting axis-aligned cells by integer depth gives painter order along
    each ray. Only the camera-facing boundary facets are needed.
    """
    n = len(x)
    keep = x >= .30
    if cut:
        keep[n//2:,:n//2,n//2:] = False
    u = np.array([1.,1.,0.])/np.sqrt(2)
    v = np.array([-1.,1.,2.])/np.sqrt(6)
    proj = np.stack([u,v],axis=1)
    camera = np.array([1,-1,1])
    tile = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    floor = np.column_stack([tile-.5,np.full(4,-.5)])@proj
    panel.fill(*floor.T,facecolor='#EDF4F6',edgecolor='#DCE7EB',linewidth=.55,zorder=0)
    pad = np.pad(keep,1)
    polygons,depths,faces = [],[],[]
    for axis,tone in enumerate(['#19786E','#38A18C','#85C9AF']):
        side = [slice(1,-1)]*3
        side[axis] = slice(2,None) if camera[axis]>0 else slice(0,-2)
        cells = np.argwhere(keep & ~pad[tuple(side)])
        if len(cells)==0:
            continue
        corner = np.zeros((4,3))
        corner[:,axis] = int(camera[axis]>0)
        corner[:,[k for k in range(3) if k!=axis]] = tile
        polygons.append(((cells[:,None,:]+corner)/n-.5)@proj)
        depths.append(cells@camera)
        faces += [tone]*len(cells)
    if polygons:
        idx = np.argsort(np.concatenate(depths),kind='stable')
        panel.add_collection(PolyCollection(np.concatenate(polygons)[idx],closed=True,
                                            facecolors=np.asarray(faces)[idx],edgecolors='face',
                                            linewidths=.16,antialiaseds=True))
    else:
        panel.text(0,.02,'Empty',ha='center',color=MUTED,fontsize=8)
    panel.set(xlim=(-.85,.85),ylim=(-.95,.86),aspect='equal')
    panel.set_axis_off()


def plate(snr,volumes,ordered,rows,volume=False):
    columns = ('truth',*ordered)
    ncol = len(columns)
    if volume:
        fig = plt.figure(figsize=(1.69*ncol+1.8,10.7))
        heading(fig, f'A  /  3D SUPPORT     •     {snr} dB',
                'Recovered volume at a common contrast threshold',
                'Each cell satisfies χ ≥ 0.30. Shells and the hollow cube have one octant removed for display only.')
    else:
        fig = plt.figure(figsize=(2.25*ncol+1.85,7.9))
        heading(fig, f'A  /  MATERIAL SECTIONS     •     {snr} dB',
                'Three views of each reconstruction',
                f'Four frequencies    /    24 switch codes    /    {CAP:g} s per inversion    /    24³ reference and 12³ estimates')
    grid = fig.add_gridspec(6,ncol,left=.118,right=.976,bottom=.082 if volume else .114,
                            top=.791 if volume else .767,wspace=.095,hspace=.15 if volume else .30)
    for i,name in enumerate(TARGETS):
        loc = plane_indices(volumes[name,'truth'],(12,12,12),name)
        for j,m in enumerate(columns):
            x = volumes[name,m]
            pos = grid[i,j].get_position(fig)
            cx,cy = (pos.x0+pos.x1)/2,(pos.y0+pos.y1)/2
            if i==0:
                fig.text(cx,.811,METHOD.get(m,m),color=COLOR.get(m,OCHRE),fontsize=10,
                         weight='bold',ha='center',va='center')
            if j==0:
                fig.text(.025,cy+.006,TARGET[name],ha='left',va='center',
                         linespacing=1.06,fontsize=9.4,weight='bold')
                dy = .030 if '\n' in TARGET[name] else .020
                info = ('Cutaway' if name in CUT else 'Full volume') if volume else (
                    'Plane '+ ' / '.join(str(k+1) for _,k in loc))
                fig.text(.025,cy-dy,info,ha='left',va='center',color=MUTED,fontsize=7.2)
            if volume:
                ax = fig.add_subplot(grid[i,j])
                cubical_projection(ax,x,name in CUT)
                if m!='truth':
                    iou = rows[name,snr,m]['iou_30']
                    fig.text(cx,pos.y0-.004,f'IoU   {float(iou):.3f}',ha='center',va='center',
                             fontsize=8,color=TEAL if m=='pf' else MUTED)
            else:
                tiles = grid[i,j].subgridspec(1,3,wspace=.044)
                for k,(fidx,cidx) in enumerate(loc):
                    a = np.take(x,fidx if m=='truth' else cidx,axis=k)
                    ax = fig.add_subplot(tiles[0,k])
                    size = np.arange(len(a)+1)
                    # Opaque dark underlay avoids false white seams in PDF viewers.
                    ax.add_patch(Rectangle((0,0),len(a),len(a),facecolor=MAP(0.),edgecolor='none',zorder=-1))
                    ax.pcolormesh(size,size,a.T,shading='flat',cmap=MAP,norm=NORM,
                                  edgecolors='face',linewidth=.24,antialiased=False,rasterized=False)
                    ax.set_aspect('equal')
                    ax.set_axis_off()
                    if i==0:
                        ax.set_title(('YZ','XZ','XY')[k],fontsize=7.4,color=MUTED,pad=3)
    if volume:
        fig.text(.025,.031,'IoU uses the complete 24³ grid, including the octant hidden in cutaways.',
                 color=MUTED,fontsize=9)
    else:
        ca = fig.add_axes([.694,.058,.277,.015])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=MAP,norm=NORM),cax=ca,
                          orientation='horizontal',ticks=[0,1,2,3,4,5.5])
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor('face')
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8,length=2.5)
        fig.text(.679,.065,'Real contrast  χ',ha='right',va='center',color=INK,fontsize=8.5)
        fig.text(.025,.065,'Plane numbers use one-based inverse-grid indices. Each row samples the same planes across methods.',
                 va='center',color=MUTED,fontsize=8.4)
    save(fig, f"{'volumes' if volume else 'slices'}_{snr}")


def outcomes(ordered,rows):
    fig,axes = plt.subplots(2,3,figsize=(13.5,8.25))
    fig.subplots_adjust(left=.134,right=.968,top=.760,bottom=.105,hspace=.525,wspace=.335)
    heading(fig,'A  /  PAIRED RESULTS     •     6 OBJECTS','Material and held-out wave errors',
            'Each small mark represents one object. Large marks show six-object medians. The same objects recur at both noise levels.')
    fig.text(.829,.926,'●   70 dB     □   80 dB',fontsize=11,ha='left',weight='bold',color=MUTED)
    metrics = (('rel_l2','Whole volume   ·   Rel-L2   ↓'),('target_interior_rel_l2','Interior   ·   Rel-L2   ↓'),
               ('background_rms','Background RMS   ↓'),('iou_30','Volume IoU   ↑'),
               ('h1_contrast_relative','Hidden probes   ↓'),('h2_contrast_relative','4.6 GHz   ↓'))
    for k,(ax,(key,label)) in enumerate(zip(axes.flat,metrics)):
        ax.set_title(label,loc='left',fontsize=12,weight='bold',pad=11)
        ax.grid(axis='x',lw=.6,color=PALE)
        ax.set_axisbelow(True)
        ax.spines[['top','left','right']].set_visible(False)
        ax.tick_params(axis='both',length=0,pad=6,labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_yticks(range(len(ordered)))
        ax.set_yticklabels([METHOD.get(m,m) if k%3==0 else '' for m in ordered],weight='bold')
        for tick,m in zip(ax.get_yticklabels(),ordered):
            tick.set_color(COLOR.get(m,OCHRE))
        ax.set_ylim(len(ordered)-.5,-.5)
        mx,mn = 0.,np.inf
        for i,m in enumerate(ordered):
            tone = COLOR.get(m,OCHRE)
            if m=='pf':
                ax.axhspan(i-.47,i+.47,facecolor='#EDF7F5',edgecolor='none',zorder=-5)
            for j,snr in enumerate(NOISE):
                z = [float(rows[t,snr,m][key]) for t in TARGETS]
                if not np.isfinite(z).all():
                    raise ValueError(f'Missing {key} for {m} {snr}')
                mx,mn = max(mx,max(z)),min(mn,min(z))
                y = i+(-.153 if j==0 else .153)
                symbol = 'o' if j==0 else 's'
                ax.hlines(y,min(z),max(z),color=tone,lw=.7,alpha=.4)
                ax.scatter(z,np.full(len(z),y),edgecolors='none',color=tone,s=12,alpha=.46,marker=symbol)
                ax.scatter(np.median(z),y,edgecolors=tone,facecolors=tone if j==0 else 'white',
                           marker=symbol,lw=1.3,s=32,zorder=6)
        pad = max(.065*(mx-mn),.025*mx)
        ax.set_xlim(mn-pad,mx+pad)
    fig.text(.025,.033,'Wave errors are normalized by the measured target response after blank subtraction. '
             'IoU uses χ ≥ 0.30 on 24³. Arrows indicate the preferred direction.',fontsize=9,color=MUTED)
    save(fig,'outcomes',svg=True)



def arrival(out,ordered,rows):
    fig,axes = plt.subplots(len(NOISE),len(ordered),figsize=(14.75,8.1),sharex=True)
    fig.subplots_adjust(left=.124,right=.967,bottom=.123,top=.765,hspace=.41,wspace=.14)
    heading(fig,'A  /  COMPUTE     •     M4 CPU','Which materials passed the four-band audit by 48 seconds?',
            'Ticks show all eligible candidates. Filled diamonds mark the selected material. Crosses give the actual return time.')
    end = max(float(rows[t,s,m]['wall_total']) for t,s,m in product(TARGETS,NOISE,ordered))
    for i,snr in enumerate(NOISE):
        for j,m in enumerate(ordered):
            ax = axes[i,j]
            tone = COLOR.get(m,OCHRE)
            ax.set_axisbelow(True)
            ax.spines[['top','left','right']].set_visible(False)
            ax.set(xlim=(-1,end+1.8),ylim=(len(TARGETS)-.5,-.5))
            ax.axvspan(CAP,end+1.8,color='#FFF0E8',zorder=-3)
            ax.axvline(CAP,color='#AD7148',lw=1.,ls=':',zorder=-1)
            ax.grid(axis='x',lw=.5,color=PALE)
            ax.axvline(0,color=PALE,lw=.8)
            ax.set_xticks([0,12,24,36,48])
            ax.set_yticks(range(len(TARGETS)))
            ax.set_yticklabels([TARGET[t].replace('\n',' ') if j==0 else '' for t in TARGETS])
            ax.tick_params(axis='both',length=0,pad=5,labelsize=8.6,labelbottom=True)
            ax.set_title(METHOD[m],color=tone,fontsize=10.3,weight='bold',pad=10)
            if j==0:
                fig.text(.03,ax.get_position().y1+.02,f'{snr} dB',color=INK,fontsize=12,weight='bold')
            for k,t in enumerate(TARGETS):
                with np.load(out/'fit'/f'{t}_{snr}_{m}.npz') as p:
                    points = p['trace'][:,0]
                row = rows[t,snr,m]
                wall,chosen = float(row['wall_total']),float(row['seconds'])
                ax.hlines(k,0,wall,lw=.78,color='#C8D7DB')
                ax.scatter(points,np.full(len(points),k),marker='|',s=65,lw=1.2,
                           color=tone,alpha=.75)
                ax.scatter(chosen,k,marker='D',s=35,edgecolors='white',linewidths=.6,color=tone,zorder=3)
                ax.scatter(wall,k,marker='x',s=28,color='#AD5726',lw=1.3,zorder=4)
    fig.text(.124,.05,'Elapsed seconds, including any online network fit. The shaded interval is past the deadline. '
             'Shared setup, validation folds and held-out predictions are timed separately.',fontsize=9,color=MUTED)
    save(fig,'timing',svg=True)


def main(source,out):
    d,files = verified(out)
    primary = tuple(m for m in d['methods'] if m not in ARCHIVE)
    FG.mkdir(exist_ok=True)
    with (EVIDENCE/'scores.csv').open() as f:
        rows = {(r['target'],int(r['snr_db']),r['method']):r for r in csv.DictReader(f)}
    if set(rows) != set(files):
        raise ValueError('Score coverage differs from sealed fit set')
    for snr in NOISE:
        volumes = {}
        for name in TARGETS:
            with np.load(source/'vault'/f'{name}.npz') as z:
                volumes[name,'truth'] = z['x_fine']
            for method in primary:
                with np.load(files[name,snr,method]) as dset:
                    volumes[name,method] = dset['x']
        for mode in (False,True):
            plate(snr,volumes,primary,rows,volume=mode)
    outcomes(primary,rows)
    arrival(out,primary,rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--out',type=Path,default=OUT)
    args = p.parse_args()
    main(args.source,args.out)
