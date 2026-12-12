"""High-resolution panels, all drawn as vectors, including the individual voxels."""
import argparse
from collections import defaultdict
import csv
import os

from common import (OUT, HERE, np, BUDGETS, prediction, NORMAL_DATA, HIGH_DATA,
                    TARGETS, STRONG)
from seal import sealed

os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
from matplotlib.ticker import MaxNLocator, FuncFormatter
from figures import plane_indices

EVIDENCE, FIGS = HERE/'evidence',HERE/'figs'
INK,MUTE,PALE,TEAL,RUST = '#122D45','#526C7A','#D2E0E5','#007C78','#AE551D'
COLORS = dict(dbim='#253f60',pf=TEAL,edge=TEAL,root=TEAL,actroot='#BB6226',avg='#CC672C',truth=INK)
LABEL = {'dbim':'DBIM–LM','pf':'Port metric','edge':'Edge metric','root':'Root · TRF','actroot':'Root · active',
         'avg':'Mean metric','truth':'Reference'}
BUDGET = {'short':'48 s','long':'300 s','full':'End of run','extended':'300 s · restart'}
TARGET = dict(zip(TARGETS,('Four cubes','Core–shell','Hollow cube',
                           'Two cubes','Crossed bars','Graded shell')))
TARGET.update({name: f"{dict(shell='Core–shell',hollow='Hollow cube',gap='Gapped pair')[name.split('_')[0]]} · {int(name[-2:])}"
               for name,_ in STRONG})
CUT={'eccentric_core_shell','hollow_cube','graded_shell',*(q for q,_ in STRONG if not q.startswith('gap'))}
COLUMNS = dict(N70=[(t,70) for t in TARGETS],N80=[(t,80) for t in TARGETS],HC=STRONG)
TAG = dict(N70='Six geometries    /    70 dB',N80='Six geometries    /    80 dB',
           HC='Three paired geometries    /    peak εᵣ = 6 or 9    /    70 dB')
MAP = LinearSegmentedColormap.from_list('real_material',[
    (0.,'#10243A'),(.06,'#184660'),(.18,'#147D8D'),(.33,'#2FB5AA'),(.51,'#AEDF88'),
    (.69,'#F1DD66'),(.86,'#FFAC58'),(1.,'#FF7149')],N=256)
HEAT = LinearSegmentedColormap.from_list('loss',['#DDF4EF','#96D4C7','#408B8D','#193E53'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
                     'axes.labelcolor':INK,'axes.edgecolor':PALE,'xtick.color':MUTE,
                     'ytick.color':MUTE,'pdf.fonttype':42,'svg.fonttype':'none',
                     'savefig.facecolor':'white','axes.titlecolor':INK})


def save(fig, slug, svg=False):
    fig.savefig(FIGS/f'{slug}.pdf')
    if svg:
        fig.savefig(FIGS/f'{slug}.svg')
    fig.savefig(FIGS/f'{slug}.png',dpi=145)
    plt.close(fig)
    print('完成矢量图', slug, flush=True)


def heading(fig, tag, title, subtitle):
    fig.text(.025,.962,tag,fontsize=9.5,color=TEAL,weight='bold',va='center')
    fig.text(.025,.915,title,fontsize=20,weight='bold',va='center')
    fig.text(.025,.869,subtitle,fontsize=10,color=MUTE,va='center')
    fig.add_artist(Line2D([.025,.975],[.842,.842],lw=.9,color=PALE,transform=fig.transFigure))


def load_rows(path):
    with (EVIDENCE/path).open() as f:
        return list(csv.DictReader(f))


def surface(ax,x,cut):
    """Visible faces of χ >= 0.30 voxels, parallel projection from (+,−,+)."""
    n=len(x)
    keep=x>=.30
    if cut:
        keep[n//2:,:n//2,n//2:]=False
    proj=np.stack([np.array([1,1,0])/np.sqrt(2),np.array([-1,1,2])/np.sqrt(6)],axis=1)
    camera=np.array([1,-1,1])
    tile=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    floor=np.column_stack([tile-.5,np.full(4,-.5)])@proj
    ax.fill(*floor.T,facecolor='#EFF4F5',edgecolor='#DDE8EA',linewidth=.5,zorder=0)
    pad=np.pad(keep,1)
    polygons,depths,faces=[],[],[]
    for axis,tone in enumerate(('#186B70','#31998C','#88CBB0')):
        side=[slice(1,-1)]*3
        side[axis]=slice(2,None) if camera[axis]>0 else slice(0,-2)
        cells=np.argwhere(keep & ~pad[tuple(side)])
        if not len(cells):
            continue
        corner=np.zeros((4,3))
        corner[:,axis]=int(camera[axis]>0)
        corner[:,[k for k in range(3) if k!=axis]]=tile
        polygons.append(((cells[:,None,:]+corner)/n-.5)@proj)
        depths.append(cells@camera)
        faces.extend([tone]*len(cells))
    if polygons:
        order=np.argsort(np.concatenate(depths),kind='stable')
        ax.add_collection(PolyCollection(np.concatenate(polygons)[order],closed=True,
                          facecolors=np.asarray(faces)[order],edgecolors='face',linewidths=.14))
    else:
        ax.text(0,.02,'Empty',ha='center',color=MUTE,fontsize=8)
    ax.set(xlim=(-.82,.82),ylim=(-.93,.86),aspect='equal')
    ax.set_axis_off()


def atlas(panel, methods, rows, volume=False):
    tasks=COLUMNS[panel]
    # Display a distinct middle pair only where the 300 s and full selections differ.
    long_any=any(rows[f'{q}_{s}',m,'long']['selected_index'] != rows[f'{q}_{s}',m,'full']['selected_index']
                 for q,s in tasks for m in methods)
    budgets=tuple(BUDGETS) if long_any else ('short','full')
    cols=[('truth','')]+[(m,b) for b in budgets for m in methods]
    upper=10. if panel=='HC' else 5.5
    norm=Normalize(0,upper)
    width=(1.94 if volume else 2.72)*len(cols)+2.
    fig=plt.figure(figsize=(width,10.8 if volume else 8.9))
    title='Recovered support in three dimensions' if volume else 'Orthogonal sections at matched physical locations'
    note=('The front octant is removed from shells and hollow cubes for display. IoU includes the full volume.' if volume
          else 'YZ, XZ and XY cuts use the same physical locations across each row. The color scale is fixed for the entire plate.')
    heading(fig, 'A    /    '+TAG[panel], title,note)
    left=1.65/width
    grid=fig.add_gridspec(6,len(cols),left=left,right=.979,bottom=.077 if volume else .104,
                          top=.767 if volume else .745,wspace=.095,hspace=.165 if volume else .34)
    for i,(name,snr) in enumerate(tasks):
        source=HIGH_DATA if panel=='HC' else NORMAL_DATA
        with np.load(source/'vault'/(name+'.npz')) as d:
            truth=d['x_fine']
        case=f'{name}_{snr}'
        loc=plane_indices(truth,(12,)*3,name)
        examples={}
        for m in methods:
            with np.load(prediction(case,m)) as d:
                x_path=d['x_path']
                for b in budgets:
                    index=int(rows[case,m,b]['selected_index'])
                    examples[m,b]=x_path[index].reshape(12,12,12) if index>=0 else None
        for j,(m,b) in enumerate(cols):
            x=truth if not j else examples[m,b]
            pos=grid[i,j].get_position(fig)
            cx,cy=(pos.x0+pos.x1)/2,(pos.y0+pos.y1)/2
            if i==0:
                fig.text(cx,.811,LABEL.get(m,m),color=COLORS.get(m,RUST),fontsize=10.5,
                         weight='bold',ha='center',va='center')
                caption='24³ fine grid' if not j else (BUDGET[b] if b!='full' or long_any else '300 s = end')
                fig.text(cx,.790,caption,color=MUTE,fontsize=8.5,ha='center',va='center')
            if j==0:
                fig.text(.28/width,cy+.010,TARGET[name],fontsize=9.2,weight='bold',va='center')
                caption=('Cutaway' if name in CUT else 'Full volume') if volume else (
                    'Planes  '+' / '.join(str(k+1) for _,k in loc))
                fig.text(.28/width,cy-.012,caption,fontsize=7.7,color=MUTE,va='center')
            if x is None:
                fig.text(cx,cy,'No 4-band state',ha='center',color=MUTE)
            elif volume:
                ax=fig.add_subplot(grid[i,j])
                surface(ax,x,name in CUT)
                if j:
                    iou=float(rows[case,m,b]['iou_30'])
                    fig.text(cx,pos.y0-.002,f'IoU   {iou:.3f}',ha='center',va='center',
                             fontsize=8,color=COLORS.get(m,RUST))
            else:
                inner=grid[i,j].subgridspec(1,3,wspace=.042)
                for k,(fine,coarse) in enumerate(loc):
                    a=np.take(x,coarse if j else fine,axis=k)
                    ax=fig.add_subplot(inner[0,k])
                    size=np.arange(len(a)+1)
                    ax.add_patch(Rectangle((0,0),len(a),len(a),facecolor=MAP(0),linewidth=0,zorder=-1))
                    ax.pcolormesh(size,size,a.T,shading='flat',cmap=MAP,norm=norm,edgecolors='face',
                                  linewidth=.23,antialiased=False,rasterized=False)
                    ax.set_aspect('equal')
                    ax.set_axis_off()
                    if i==0:
                        ax.set_title(('YZ','XZ','XY')[k],fontsize=7.25,color=MUTE,pad=2.8)
                if j:
                    l2=float(rows[case,m,b]['rel_l2'])
                    fig.text(cx,pos.y0-.008,f'Rel-L2   {l2:.3f}',ha='center',va='center',
                             fontsize=7.7,color=COLORS.get(m,RUST))
    if volume:
        fig.text(.025,.034,'Material support uses a common contrast threshold of 0.30. Fine-grid counts use repeated inverse voxels.',
                 color=MUTE,fontsize=8.7)
    else:
        ca=fig.add_axes([.712,.044,.262,.016])
        ticks=([0,1,2,3,4,5.5] if upper==5.5 else [0,2,4,6,8,10])
        cb=fig.colorbar(plt.cm.ScalarMappable(cmap=MAP,norm=norm),cax=ca,
                        orientation='horizontal',ticks=ticks)
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor('face')
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8,length=2.5)
        fig.text(.702,.052,'Real contrast  χ',ha='right',va='center',color=INK,fontsize=8.5)
        fig.text(.025,.052,'Plane numbers use one-based indices on the 12³ reconstruction grid.',
                 va='center',color=MUTE,fontsize=8.5)
    save(fig,('volumes_' if volume else 'slices_')+panel)


def frame(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='both',pad=3,labelsize=8.4,length=2.5)
    ax.grid(lw=.55,color=PALE,alpha=.8)
    ax.set_axisbelow(True)


def phase(methods,rows):
    traces=defaultdict(list)
    for record in load_rows('trajectory.csv'):
        if float(record['initial'])==.025:
            traces[record['case'],record['method']].append(record)
    fig,axes=plt.subplots(3,6,figsize=(17.4,9.75))
    fig.subplots_adjust(left=.065,right=.977,top=.758,bottom=.12,wspace=.37,hspace=.55)
    heading(fig,'A    /    18 PAIRED CONDITIONS    •    POST-SEAL DIAGNOSTIC',
            'Training mismatch and weak-direction error along each trajectory',
            'Each line follows accepted four-band materials. The horizontal axis runs from larger training mismatch to smaller mismatch.')
    legend=[Line2D([0],[0],label=LABEL.get(m,m),color=COLORS.get(m,RUST),lw=2) for m in methods]
    legend += [Line2D([0],[0],label=label,color=INK,marker=sym,ls='',mfc='white' if sym!='o' else INK)
               for sym,label in [('s','4-band entry'),('D','48 s'),('o','End of run')]]
    fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.984,.981),ncol=len(legend),
               frameon=False,fontsize=9,handlelength=1.6,columnspacing=1.25)
    for i,(panel,tasks) in enumerate(COLUMNS.items()):
        for j,(t,snr) in enumerate(tasks):
            ax=axes[i,j]
            key=f'{t}_{snr}'
            ax.set_title(TARGET[t],loc='left',fontsize=10.5,pad=7,weight='bold')
            frame(ax)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if j==0:
                ax.set_ylabel(dict(N70='70 dB',N80='80 dB',HC='High contrast')[panel],
                              weight='bold',color=TEAL,fontsize=10,labelpad=7)
            for m in methods:
                color=COLORS.get(m,RUST)
                path=traces[key,m]
                x=np.array([float(q['train_sigma']) for q in path])
                y=np.array([float(q['x_weak_square']) for q in path])
                ax.plot(x,y,lw=1.35,color=color,alpha=.93)
                ax.plot(x[0],y[0],marker='s',ms=4.6,mfc='white',mec=INK,ls='',zorder=5)
                a=int(rows[key,m,'short']['selected_index'])
                if a>=0:
                    ax.plot(x[a],y[a],marker='D',ms=5.5,mfc='white',mec=color,ls='',zorder=6)
                ax.plot(x[-1],y[-1],marker='o',ms=4.2,color=color,ls='',zorder=7)
            ax.set_xscale('log')
            ax.invert_xaxis()
            lo,hi=sorted(ax.get_xlim())
            ticks=np.geomspace(lo*(hi/lo)**.07,hi/(hi/lo)**.07,3)
            ax.set_xticks(ticks,labels=[f'{a:.2g}' if a<10 else f'{a:.0f}' for a in ticks])
            ax.minorticks_off()
    fig.text(.011,.439,'Absolute squared error in weak nonzero directions',rotation=90,ha='center',
             va='center',weight='bold',fontsize=10.5)
    fig.text(.53,.061,'Training mismatch in noise units    /    log scale, decreasing to the right',
             weight='bold',fontsize=10.5,ha='center')
    fig.text(.025,.022,'Weak directions use a fixed real-material Jacobian at the reference, computed after sealing. Vertical scales vary by object.',
             color=MUTE, fontsize=9)
    save(fig,'weak_phase',True)


def basin(methods,rows):
    """Discrete starting-material sweep, no interpolation between six grid cells."""
    metrics=(('rel_l2','Whole material'),('x_weak_over_truth','Weak energy / truth'),
             ('h1_clean_contrast_relative','Hidden probes'),('h2_clean_contrast_relative','4.6 GHz wave'))
    groups=[(b,m) for b in ('short','full') for m in methods]
    fig,axes=plt.subplots(len(groups),4,figsize=(13,2.05*len(groups)+2.35))
    fig.subplots_adjust(left=.158,right=.963,bottom=.121,top=.755,hspace=.4,wspace=.35)
    heading(fig,'A    /    DISCRETE CONVERGENCE STUDY    •    CORE–SHELL    •    70 dB',
            'Sensitivity to the initial contrast in a high-contrast shell',
            'Each cell represents one fit from a spatially uniform start. Darker cells indicate larger errors within each column.')
    x0=(.025,.5,1.5)
    for j,(metric,title) in enumerate(metrics):
        cells={}
        for b,m in groups:
            for i,peak in enumerate((6,9)):
                for k,initial in enumerate(x0):
                    case=f'shell_e{peak:02}_70'+('' if k==0 else f'_init{int(100*initial):03}')
                    record=rows[case,m,b]
                    value=record.get(metric)
                    cells[b,m,i,k]=float(value) if value else np.nan
        allvals=np.array(list(cells.values()))
        lo,hi=np.nanmin(allvals),np.nanmax(allvals)
        norm=Normalize(lo,max(hi,lo+1.e-10))
        for i,(b,m) in enumerate(groups):
            ax=axes[i,j]
            mat=np.array([[cells[b,m,row,col] for col in range(3)] for row in range(2)])
            ax.pcolormesh(np.arange(4),np.arange(3),mat,cmap=HEAT,norm=norm,
                          edgecolors='white',lw=2.5,rasterized=False)
            for row,col in np.ndindex(mat.shape):
                v=mat[row,col]
                text='—' if not np.isfinite(v) else f'{v:.3f}'
                ax.text(col+.5,row+.5,text,ha='center',va='center',weight='bold',
                        color='white' if np.isfinite(v) and norm(v)>.59 else INK,fontsize=10)
            ax.set_xlim(0,3)
            ax.set_ylim(2,0)
            ax.set_yticks([.5,1.5],['6','9'])
            ax.set_xticks([.5,1.5,2.5],['.025','.5','1.5'])
            ax.tick_params(length=0,labelsize=9)
            ax.spines[:].set_visible(False)
            if i==0:
                ax.set_title(title,loc='left',weight='bold',fontsize=11.5,pad=10)
            if j==0:
                pos=ax.get_position()
                cy=.5*(pos.y0+pos.y1)
                fig.text(.025,cy+.009,LABEL.get(m,m),fontsize=10.8,weight='bold',
                         color=COLORS.get(m,RUST),va='center')
                fig.text(.025,cy-.014,BUDGET[b],fontsize=9,color=MUTE,va='center')
    fig.text(.025,.060,'Horizontal axis    Initial contrast χ₀                       Vertical axis    Peak relative permittivity εᵣ',
             fontsize=10,weight='bold')
    fig.text(.025,.027,'Wave errors use clean blank-subtracted references. These discrete trials do not delimit a continuous basin of attraction.',
             fontsize=9,color=MUTE)
    save(fig,'basin',True)


def comparison(methods,rows,supplement=False):
    measurements=(('rel_l2','Full image'),('target_interior_rel_l2','Interior'),
                  ('background_rms','Background'),('iou_30','IoU · pp'),
                  ('x_weak_square','Weak energy'),('h1_clean_contrast_relative','H1'),
                  ('h2_clean_contrast_relative','H2'))
    budgets=('extended',) if supplement else tuple(BUDGETS)
    series=[(b,m) for b in budgets for m in methods[1:]]
    cohort=(('N70','70 dB'),('N80','80 dB'),('HC06','Peak 6'),('HC09','Peak 9'))
    panel=LinearSegmentedColormap.from_list('direction',['#A74522','#F6CCB6','#F4F6F5','#ADDCD2','#00766F'])
    norm=Normalize(-20,20,clip=True)
    fig,axes=plt.subplots(len(series),1,figsize=(13,2.2*len(series)+2.95),squeeze=False)
    fig.subplots_adjust(left=.217,right=.969,bottom=.135,top=.747,hspace=.22)
    tag=('A    /    300 s CONTINUATION    •    SEPARATE SENSITIVITY ANALYSIS' if supplement
         else 'A    /    PAIRED EFFECTS    •    MEDIAN ACROSS GEOMETRIES')
    heading(fig,tag,
            'Change from the matched one-stage reconstruction',
            'Positive values favor the new method. Each percentage compares the same object, acquisition and time allowance.')
    for i,(b,m) in enumerate(series):
        ax=axes[i,0]
        values=np.empty((len(cohort),len(measurements)))
        for r,(g,_) in enumerate(cohort):
            ids=[k for (k,a,t),v in rows.items() if a==m and t==b and v['group']==g
                 and float(v['initial'])==.025 and v['eligible']=='True' and rows[k,'dbim',b]['eligible']=='True']
            for c,(metric,_) in enumerate(measurements):
                deltas=[]
                for k in ids:
                    ref=float(rows[k,'dbim',b][metric])
                    new=float(rows[k,m,b][metric])
                    if metric=='iou_30':
                        deltas.append((new-ref)*100)
                    elif ref>0:
                        deltas.append((1-new/ref)*100)
                values[r,c]=np.nanmedian(deltas) if deltas else np.nan
        ax.pcolormesh(np.arange(len(measurements)+1),np.arange(len(cohort)+1),values,
                      cmap=panel,norm=norm,edgecolors='white',lw=2,rasterized=False)
        for r,c in np.ndindex(values.shape):
            v=values[r,c]
            txt=('—' if not np.isfinite(v) else ('0.0' if abs(v)<.05 else f'{v:+.1f}'))
            ax.text(c+.5,r+.5,txt,ha='center',va='center',fontsize=10.2,weight='bold',
                    color='white' if abs(v)>15 else INK)
        ax.set(xlim=(0,len(measurements)),ylim=(len(cohort),0))
        ax.set_yticks(np.arange(len(cohort))+.5,[item[1] for item in cohort],weight='bold')
        ax.tick_params(length=0,labelsize=9.5,pad=7)
        ax.set_xticks(np.arange(len(measurements))+.5,[item[1] if i==0 else '' for item in measurements],
                      weight='bold',color=INK)
        ax.xaxis.tick_top()
        ax.spines[:].set_visible(False)
        pos=ax.get_position()
        cy=.5*(pos.y0+pos.y1)
        fig.text(.025,cy+.012,LABEL.get(m,m),weight='bold',fontsize=11.3,color=COLORS.get(m,RUST))
        fig.text(.025,cy-.016,BUDGET[b],fontsize=9.6,color=MUTE)
    fig.text(.025,.079,'Relative error reduction (%)     /     IoU gain in percentage points (pp)     /     Clean, blank-subtracted H1 and H2',
             fontsize=9.5,weight='bold')
    fig.text(.025,.037,'The two noise levels share six geometries. The two high contrasts share three. Color saturates at ±20. Values remain unclipped.',
             color=MUTE,fontsize=9)
    save(fig,'paired_extended' if supplement else 'paired',True)


def timings(methods,rows):
    traces=defaultdict(list)
    for r in load_rows('trajectory.csv'):
        traces[r['case'],r['method']].append(r)
    order=[k for (k,m,b) in rows if m=='dbim' and b=='full']
    fig,axes=plt.subplots(1,len(methods),figsize=(6.3*len(methods)+2,10.9),sharex=True,squeeze=False)
    fig.subplots_adjust(left=.195,right=.965,top=.761,bottom=.106,wspace=.09)
    heading(fig,'A    /    ACTUAL WALL CLOCK    •    SHARED CONTINUATION FULLY CHARGED',
            'When each material passed the original four-band audit',
            'Ticks are accepted candidates. A filled circle marks a converged run and a cross marks a stop without convergence.')
    slow=max(float(rows[k,m,'full']['wall_total']) for k in order for m in methods if (k,m,'full') in rows)
    ticks=np.array([.1,.2,.5,1,2,5,10,20,48,100,300,600,1200,2400,4800,9600])
    left=max(1.e-3,.86*min(float(rows[k,m,'full']['first_seconds']) for k in order for m in methods if (k,m,'full') in rows))
    right=max(330.,1.11*slow)
    ticks=ticks[(ticks>=left)&(ticks<=right)]
    for j,m in enumerate(methods):
        ax=axes[0,j]
        color=COLORS.get(m,RUST)
        ax.set_title(LABEL.get(m,m),loc='left',color=color,pad=11,fontsize=12,weight='bold')
        ax.set_xscale('log')
        ax.set_xlim(left,right)
        ax.set_ylim(len(order)-.3,-.8)
        labels=[]
        for i,key in enumerate(order):
            if (key,m,'full') not in rows:
                ax.text(.5,i,'Not scheduled',ha='center',va='center',color=MUTE,
                        transform=ax.get_yaxis_transform(),fontsize=8)
                labels.append('')
                continue
            final=rows[key,m,'full']
            values=np.array([float(v['seconds']) for v in traces[key,m]])
            wall=float(final['wall_total'])
            marker='o' if int(final['status'])>0 else 'x'
            if i%2==0:
                ax.axhspan(i-.46,i+.46,color='#F4F7F8',zorder=-2)
            ax.hlines(i,values[0],wall,lw=.9,color=color,alpha=.48)
            ax.vlines(values,i-.19,i+.19,lw=.5,color=color,alpha=.62)
            ax.scatter(wall,i,marker=marker,s=27,lw=1.25,color=color,zorder=6)
            target=final['target']
            info=f"{final['snr_db']} dB" if final['group'].startswith('N') else f"χ₀ = {final['initial']}"
            labels.append(TARGET[target]+'   /   '+info)
        for t in (48,300):
            ax.axvline(t,color=RUST,lw=.95,ls=(0,(4,3)))
        ax.set_yticks(np.arange(len(order)),labels if j==0 else ['']*len(labels))
        ax.set_xticks(ticks,[f'{t:g}' for t in ticks])
        ax.tick_params(axis='both',length=0,pad=6,labelsize=8.6)
        ax.minorticks_off()
        ax.spines[['top','right','left']].set_visible(False)
    fig.text(.58,.055,'Elapsed seconds    /    logarithmic axis',ha='center',weight='bold',fontsize=10)
    fig.text(.025,.025,'Dashed lines mark 48 s and 300 s. Fixture setup, the 48 s acquisition and endpoint predictions are reported separately.',
             fontsize=9,color=MUTE)
    save(fig,'timing',True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--skip-atlas',action='store_true')
    args=p.parse_args()
    methods=sealed()['methods']
    rows={(r['case'],r['method'],r['budget']):r for r in load_rows('metrics.csv')}
    FIGS.mkdir(exist_ok=True)
    comparison(methods,rows)
    extended={(r['case'],r['method'],r['budget']):r for r in load_rows('wall_metrics.csv')}
    comparison(methods,extended,True)
    phase(methods,rows)
    basin([m for m in methods if m!='actroot'],rows)
    timings(methods,rows)
    if not args.skip_atlas:
        for panel in COLUMNS:
            for volume in (False,True):
                atlas(panel,methods,rows,volume)
