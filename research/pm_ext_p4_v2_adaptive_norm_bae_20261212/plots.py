"""Publication SVG with all cases and fixed views. No bitmap content."""
import os,math,itertools,json
from collections import defaultdict
from pathlib import Path
from assess import *
from transfer import move
WORK=OUT
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(WORK/'mpl'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,to_hex
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

DST=Path(os.environ.get('PM_V2_FIGURES',HERE/'figures'))
INK='#0e283b';GREY='#536879';GRID='#dae4e9';BLUE='#255d9d';TEAL='#008371';RED='#bd4a27';PLUM='#764b91'
mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','font.size':10.,
  'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':GRID,'axes.labelcolor':GREY,
  'axes.titlecolor':INK,'axes.titleweight':'bold','text.color':INK,'xtick.color':GREY,'ytick.color':GREY,
  'lines.solid_capstyle':'round','lines.solid_joinstyle':'round','svg.hashsalt':'PM-P4-v2'})
SHADES=['#0e203d','#145b82','#1f9d9d','#7ac399','#ecdd7a','#ff9b4c','#db432e']
PALETTE=LinearSegmentedColormap.from_list('pm',SHADES,256)
NAMES=('Four cubes','Eccentric shell','Hollow cube','Two cubes','Crossed bars','Graded shell')
LABELS=['Fine grid','Ideal 16   /   L2','Ideal 16   /   PM-BAE','Switched 4   /   L2','Switched 4   /   PM-BAE']
def save(fig,stem):
    fig.savefig(DST/(stem+'.svg'),metadata={'Date':None},facecolor='white')
    if os.environ.get('V2_PREVIEW'):
        d=Path(os.environ['V2_PREVIEW']);d.mkdir(exist_ok=True,parents=True)
        fig.savefig(d/(stem+'.png'),dpi=120,facecolor='white')
    plt.close(fig)
def tones():
    return {s:[to_hex(np.clip(a[:3]*s,0,1)) for a in PALETTE(np.arange(256))] for s in (1.,.78,.89,1.09)}
SWATCH=tones()
def tone(v,shade=1.):
    return SWATCH[shade][min(255,max(0,int(v*(256/5.5))))]
def text(x,y,msg,size=15,bold=False,c=INK,anchor='middle'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{msg}</text>'
def begin(W,H,heading,n,detail):
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
      f'<title>{heading}</title>',f'<rect width="{W}" height="{H}" fill="white"/>',text(26,37,heading,25,True,anchor='start'),
      text(26,66,f'{n}³ reporting grid   /   {2*n}³ reference   /   70 dB   /   '+detail,16,c=GREY,anchor='start')]
    return s
def volume(x,cx,cy,extent=78.,threshold=.30):
    """Painter order fixed in all views, one solid polygon per visible voxel face."""
    b=x>=threshold;N=len(x);out=[]
    def project(i,j,k):
        return ((i-j)*.866,(i+j)*.45-k)
    for a in sorted(zip(*np.where(b)),key=sum):
        for k,shade in enumerate([.78,.89,1.09]):
            n=list(a);n[k]+=1
            if n[k]<N and b[tuple(n)]:continue
            pts=[]
            for e,f in ((0,0),(1,0),(1,1),(0,1)):
                v=n.copy();v[(k+1)%3]+=e;v[(k+2)%3]+=f
                px,py=project(*[i/N-.5 for i in v])
                pts.append(f'{cx+extent*px:.1f},{cy+extent*py:.1f}')
            c=tone(x[a],shade)
            out.append(f'<polygon fill="{c}" stroke="{c}" stroke-width=".42" points="{" ".join(pts)}"/>')
    return out

def header(fig,head,sub):
    fig.text(.035,.947,head,size=18,weight='bold')
    fig.text(.035,.904,sub,size=11,color=GREY)
def title(ax,s,mode='y'):
    ax.set_title(s,loc='left',pad=12,fontsize=12)
    ax.set_axisbelow(True);ax.grid(axis=mode,color=GRID,lw=.7)
    ax.tick_params(length=3,colors=GREY)
def extract(data,**keys):return [r for r in data if all(str(k)==r[q] for q,k in keys.items())]
def colorlegend(fig,labels,cols,marks=None,y=.02,ncol=None,fontsize=10):
    lines=[Line2D([],[],color=c,lw=1.9 if marks is None else 0,marker='o' if marks is None else marks[i],
                  markersize=7,label=l) for i,(l,c) in enumerate(zip(labels,cols))]
    fig.legend(handles=lines,loc='lower center',bbox_to_anchor=(.5,y),frameon=False,ncol=ncol or len(cols),fontsize=fontsize)
def spectral():
    fig,axes=plt.subplots(2,2,figsize=(12.35,8.0))
    fig.subplots_adjust(left=.081,bottom=.104,right=.97,top=.805,wspace=.24,hspace=.54)
    header(fig,'Which error directions move the held waves?', 'Ideal 16 ports    /    16³ reporting grid    /    Six paired targets at 70 dB    /    Local response about the V8 fit')
    m=extract(read(RESULTS/'modes.csv'),n=16,view='ideal')
    f=extract(read(RESULTS/'factorial_summary.csv'),n=16,view='ideal')
    c=extract(read(RESULTS/'fixed_summary.csv'),n=16,view='ideal')
    ax=axes[0,0]
    title(ax,'a    Precision along each material direction','both')
    ax.set(xscale='log',yscale='log',xlabel='Thermally scaled singular value',ylabel='Retained precision (%)')
    for j in range(6):
        p=arrays(OUT/'spectra'/f'n16_{j}_ideal.npz')
        mask=p['s']>1.e-3
        ax.scatter(p['s'][mask],100*p['curvature'][mask],s=6,alpha=.45,color=TEAL,linewidths=0)
    ax.axhline(100,color=INK,lw=1.2,ls='--');ax.text(.96,.78,'Thermal',color=INK,ha='right',transform=ax.transAxes)
    ax.set_ylim(.07,210)
    ax=axes[0,1];title(ax,'b    Signed change in held-wave squared error')
    pos=np.arange(5)
    for i,(k,label,color) in enumerate((('h1_contrib','H1',BLUE),('h2_contrib','H2',RED))):
        z=np.array([[float(r[k]) for r in extract(m,band=b)] for b in pos])
        # Each object's five contributions sum exactly. Mean preserves this signed decomposition.
        ax.bar(pos+(i-.5)*.37,z.mean(1),.34,label=label,color=color)
    ax.axhline(0,color=GREY,lw=.8)
    ax.set_xticks(pos,['≤ 1','1 – 10','10 – 100','> 100','Other'])
    ax.set_xlabel('Singular-value band');ax.set_ylabel('Mean contribution (σ²)')
    ax.legend(frameon=False,ncol=2,loc='upper left')
    ax=axes[1,0];title(ax,'c    One-step intervention at fixed tangent')
    pos=np.arange(5)
    for i,(key,lab,col) in enumerate([('h1_sigma','H1',BLUE),('h2_sigma','H2',RED)]):
        y=[float(extract(f,arm=a)[0][key]) for a in ('heat','mean','scalar','cov','both')]
        ax.plot(pos,y,marker='o' if i==0 else 's',ms=6,c=col,lw=1.7,label=lab)
        for x,v in zip(pos,y):ax.annotate(f'{v:.2f}',(x,v),xytext=(0,7),textcoords='offset points',color=col,ha='center',fontsize=9)
    ax.set(ylim=(0,22),ylabel='Median wave error (σ)',xlim=(-.35,4.35))
    ax.set_xticks(pos,['Thermal','Mean','Scalar','Covariance','Joint'])
    ax=axes[1,1];title(ax,'d    Readout only, with fixed material')
    pos=np.array([0,1,2.5,3.5,5,6])
    for i,(key,col) in enumerate([('h1_sigma',BLUE),('h2_sigma',RED)]):
        z=[float(extract(c,arm=a,readout=b)[0][key]) for a in ('x','scalar','BAE') for b in ('original','prolong')]
        x=pos+(i-.5)*.35
        ax.bar(x,z,.32,color=col)
        for j,(u,v) in enumerate(zip(x,z)):ax.text(u,v+.36,f'{v:.1f}',ha='center',size=8.6,color=col)
    ax.set(ylim=(0,18),ylabel='Median wave error (σ)')
    ax.set_xticks(pos,['V8\ncoarse','V8\nfine','Scalar\ncoarse','Scalar\nfine','BAE\ncoarse','BAE\nfine'])
    save(fig,'spectral')
def safeguard():
    r=read(RESULTS/'innovation.csv')
    fig,axes=plt.subplots(1,2,figsize=(12.35,5.6))
    fig.subplots_adjust(left=.082,bottom=.203,right=.975,top=.718,wspace=.23)
    fig.text(.035,.928,'A thermal reference test for adaptive weighting',size=18,weight='bold')
    fig.text(.035,.867,'Frozen pilot subspaces    /    24 conditions on six objects    /    Matched Gaussian noise and observed innovations shown separately',color=GREY,size=10.8)
    idx=['12³\nideal','12³\nswitched','16³\nideal','16³\nswitched']
    colors=[BLUE,RED,TEAL];groups=[extract(r,n=n,view=v) for n in (12,16) for v in METHOD]
    ax=axes[0];title(ax,'a    Efficiency on matched thermal noise')
    for i,(k,col) in enumerate(zip(('v1_vr','capped_vr','conditional_vr'),colors)):
        for j,g in enumerate(groups):
            a=np.array([100/float(row[k]) for row in g])
            x=j+(i-1)*.24
            ax.scatter(x+np.linspace(-.067,.067,len(g)),a,c=col,s=18,alpha=.65,edgecolor='none')
            ax.plot([x-.095,x+.095],[np.median(a)]*2,color=col,lw=2)
    ax.axhline(97,color=GREY,lw=1.,ls='--')
    ax.set_xticks(range(4),idx);ax.set(ylabel='Thermal / weighted risk (%)',ylim=(0,108))
    ax=axes[1];title(ax,'b    Innovation at the observed pilot')
    ax.set_yscale('log')
    for j,g in enumerate(groups):
        a=np.array([float(row['detector'])/float(row['threshold']) for row in g])
        ax.scatter(j+np.linspace(-.21,.21,len(g)),a,c=[RED if b>1 else INK for b in a],s=32)
    ax.axhline(1,color=GREY,lw=1.,ls='--')
    ax.set_xticks(range(4),idx);ax.set_ylabel('Energy / nominal rejection threshold')
    ax.set_xlim(-.5,3.5)
    colorlegend(fig,['Original BAE','Capped precision','Capped with test'],colors,y=.015)
    save(fig,'guard')


def slab_names(fault):
    if fault=='four':return ['Fine reference','Thermal L2','Automatic 18³','Nominal 23³','Automatic 23³'],fault
    if fault in ('fresh','extra'):
        z='Continue' if fault=='fresh' else 'Mid'
        return ['Fine reference','Ideal 16   /   '+z,'Ideal 16   /   Gated','Switched 4   /   '+z,'Switched 4   /   Gated'],fault
    if fault:return ['Fine reference','Thermal L2','Nominal mid','Auto coarse','Auto mid'],f'fault{fault}'
    return ['Fine reference','Ideal 16   /   V8','Ideal 16   /   Mid','Switched 4   /   V8','Switched 4   /   Mid'],'a'
def slab_data(n,t,fault):
    from score_images import loc
    if fault=='four':
        i=300+TARGETS.index(t);j=OUT/'four'
        data=[arrays(j/'vault'/f'u{i}.npz')['x_fine']]
        for arm in ('base_heat','auto_mid','base_fixed23','auto_fixed23'):
            data.append(move(arrays(j/'image'/f'c{i}_{arm}.npz')['x'],n))
        return data
    if fault=='fresh':
        u=f'u{200+TARGETS.index(t)}';j=OUT/'fresh'
        data=[arrays(j/'vault'/(u+'.npz'))['x_fine']]
        for v in METHOD:
            for role in ('repeat','adapt'):
                f,=(j/'image').glob(f'{u}_{v}_*_{role}.npz')
                data.append(move(arrays(f)['x'],n))
        return data
    data=[vault(n,t)['x_fine']]
    if fault=='extra':
        for v in METHOD:
            k=f'n{n}_{TARGETS.index(t)}_{v}'
            for role in ('mid','adapt'):data.append(move(arrays(loc(k,'base',role))['x'],n))
    elif fault:
        k=extract(read(RESULTS/'faults.csv'),k=fault,mode='parent',target=t)[0]['key']
        for m,u in [('base','heat'),('base','mid'),('auto','cool'),('auto','mid')]:
            data.append(move(arrays(loc(k,m,u))['x'],n))
    else:
        for v in METHOD:
            k,p=raw(n,t,v)
            data.extend([p['x']['x'],move(arrays(loc(k,'base','mid'))['x'],n)])
    return data
def slices(n,fault=0):
    LABELS,tag=slab_names(fault)
    W,H=1640,865
    heading={'four':'Four incorrect contacts on six new materials','fresh':'Independent transfer cases','extra':'Resolution selected by the training discrepancy'}.get(fault,
             f'Four-port recovery with {fault} incorrect switch codes' if fault else 'Orthogonal sections of all six reconstructions')
    s=begin(W,H,heading,n,'Fixed planes for every method in a row. Values below each group give relative L2.')
    rows=[]
    for j,h in enumerate(LABELS):
        x=172+j*292
        s.append(text(x+137,109,h,18,True,TEAL if j in (2,4) else INK))
        for k,w in enumerate(('YZ','XZ','XY')):s.append(text(x+45+k*92,131,w,13,c=GREY))
    for i,t in enumerate(TARGETS):
        data=slab_data(n,t,fault);y=142+i*113
        # Pick maximum integrated squared contrast on the projected reference, independent of method.
        coarse=move(data[0],n)
        planes=[int(np.argmax((coarse**2).sum(tuple(j for j in range(3) if j!=k)))) for k in range(3)]
        s.extend([text(24,y+37,("Trial "+str(i+(200 if fault=="fresh" else 300))) if fault in ("fresh","four") else NAMES[i],16,True,anchor='start'),
          text(24,y+58,'i, j, k = '+', '.join(str(i) for i in planes),13,c=GREY,anchor='start')])
        for j,X in enumerate(data):
            x=172+j*292
            for k,p in enumerate(planes):
                # Fine data are averaged only over the displayed slab thickness.
                slab=(np.take(X,[2*p,2*p+1],axis=k).mean(axis=k) if j==0 else np.take(X,p,axis=k)).T[::-1]
                s.append(f'<g transform="translate({x+92*k} {y}) scale({88/len(slab)})" shape-rendering="crispEdges">')
                s.append(f'<rect width="{len(slab)}" height="{len(slab)}" fill="{tone(0)}"/>')
                paths=defaultdict(list)
                for a,line in enumerate(slab):
                    b=0
                    for color,group in itertools.groupby(map(tone,line)):
                        m=len(list(group))
                        if color!=tone(0):paths[color].append(f'M{b} {a}h{m}v1h-{m}Z')
                        b+=m
                for color,d in paths.items():s.append(f'<path fill="{color}" d="{"".join(d)}"/>')
                s.append('</g>')
            if j:
                e=np.linalg.norm(coarse-X)/np.linalg.norm(coarse)
                s.append(text(x+137,y+104,format(e,'.4f'),15,True,TEAL if j%2==0 else INK))
    s.append(text(685,850,'Real contrast   Re(εᵣ) − 1',15,True,anchor='end'))
    for i in range(220):s.append(f'<rect x="{705+2*i}" y="837" width="2.1" height="12" fill="{tone(5.5*i/219)}"/>')
    s.append(text(698,848,'0',13,anchor='end'));s.append(text(1154,848,'5.5',13,anchor='start'))
    (DST/f'{tag}_slices_{n}.svg').write_text('\n'.join(s+['</svg>']))
def volumes(n,fault=0):
    LABELS,tag=slab_names(fault)
    W,H=1260,1118
    s=begin(W,H,'Recovered support at a fixed contrast of 0.30',n,'Each number is the recovered volume divided by the reference volume.')
    for j,h in enumerate(LABELS):s.append(text(244+219*j,108,h,17,True,TEAL if j in (2,4) else INK))
    for i,t in enumerate(TARGETS):
        data=slab_data(n,t,fault);cy=189+i*164
        s.append(text(20,cy+6,("Trial "+str(i+(200 if fault=="fresh" else 300))) if fault in ("fresh","four") else NAMES[i],15,True,anchor='start'))
        if i:s.append(f'<path d="M20 {cy-68}H1238" stroke="{GRID}"/>')
        for j,X in enumerate(data):
            cx=244+j*219
            s.extend(volume(X,cx,cy,77))
            s.append(text(cx,cy+87,format(np.mean(X>=.30)/np.mean(data[0]>=.30),'.2f')+'×',15,True,TEAL if j in (2,4) else INK))
    (DST/f'{tag}_volumes_{n}.svg').write_text('\n'.join(s+['</svg>']))
def frontier(extra=False):
    rows=read(RESULTS/'frontier.csv')
    if extra:
        rows=[r for r in rows if r['arm'] not in ('scalar','lift','project','fine')]
        metrics=['rel_l2','h1_sigma','h2_sigma']
        for r in read(RESULTS/'refine_A_summary.csv'):
            rows.append({k:r[k] for k in ['n','view','arm',*metrics]})
        for r in rows:
            data=extract(rows,n=r['n'],view=r['view'])
            w=np.array([float(r[q]) for q in metrics])
            z=np.array([[float(t[q]) for q in metrics] for t in data])
            r['front']=int(not np.any((z<=w).all(1)&(z<w).any(1)))
            r['pass_goal']=int(w[0]<=(.22 if r['view']=='ideal' else .26) and (w[1:]<z[0,1:]).all())
        csvout('frontier_extra',rows)
    fig,axes=plt.subplots(2,4,figsize=(14.1,7.6),sharex='col')
    fig.subplots_adjust(left=.058,right=.984,bottom=.205,top=.79,wspace=.24,hspace=.26)
    header(fig,'Training-driven refinement on nonmatching grids' if extra else 'Material and held-wave error across two arrays',
           'Each point is a componentwise median over six objects. Dark rings identify non-dominated triples in material, H1 and H2.')
    styles={'x':('V8 L2',INK,'o'),'BAE':('P4 BAE',PLUM,'D'),'scalar':('Scalar','#9a89b5','x'),
            'cool':('Coarse TV','#587db0','s'),'lift':('Tied subcells','#db953d','^'),
            'project':('Projected readout','#8499a0','P'),'tilt':('Mid + BAE','#23a6c0','+'),
            'fine':('Matched grid',RED,'v'),'mid':('Mid grid',TEAL,'o')}
    if extra:
        styles={k:v for k,v in styles.items() if k in ('x','BAE','cool','mid','tilt')}
        styles.update(repeat=('More steps','#995f15','^'),adapt=('Gated refinement',RED,'*'))
    for c,(n,v) in enumerate([(12,'ideal'),(16,'ideal'),(12,'coded'),(16,'coded')]):
        data=extract(rows,n=n,view=v)
        for r,h in enumerate(('h1_sigma','h2_sigma')):
            ax=axes[r,c];ax.set_axisbelow(True);ax.grid(color=GRID,lw=.65)
            if c==0:ax.set_ylabel(('Held probe H1' if r==0 else 'Off-band H2')+' (σ)')
            if r==0:ax.set_title(('Ideal 16' if v=='ideal' else 'Switched 4')+f'   /   {n}³',size=12,loc='left',pad=11)
            else:ax.set_xlabel('Relative L2')
            ax.set_xlim(0,max(float(a['rel_l2']) for a in data)*1.11)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.set_ylim(0,1.13*max(float(a[h]) for a in data))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            x0=.22 if v=='ideal' else .26;y0=float(extract(data,arm='x')[0][h])
            ax.fill_between([0,x0],0,y0,color='#e5f4ef')
            ax.plot([0,x0,x0],[y0,y0,0],color='#5a998c',ls='--',lw=.8)
            for method,(_,col,shape) in styles.items():
                a=extract(data,arm=method)[0];x=float(a['rel_l2']);y=float(a[h])
                if int(a['front']):ax.scatter(x,y,facecolor='none',edgecolor=INK,s=180,lw=1.3,zorder=4)
                ax.plot(x,y,ms=11 if shape=='*' else (8 if shape in ('x','+') else 7),marker=shape,mec=col if shape in ('x','+') else 'white',
                        mew=1.5 if shape in ('x','+') else .7,color=col,lw=0,zorder=5)
    colorlegend(fig,*zip(*styles.values()),y=.08,fontsize=9)
    fig.text(.5,.045,'Shading marks the material target and improvement over V8 on that wave. Both projections must pass together.',
            ha='center',color=GREY,size=10)
    save(fig,'frontier_extra' if extra else 'frontier')
def path_fig():
    data=extract(read(RESULTS/'paths_summary.csv'),q=8)
    fig,axes=plt.subplots(2,2,figsize=(12.4,7.6))
    fig.subplots_adjust(left=.084,right=.975,bottom=.152,top=.805,wspace=.25,hspace=.51)
    header(fig,'Finite wave changes along the material path',
           'V8 to P4 BAE   /   Eight-point integration on a fixed segment   /   Signed contributions add within each object, then average across six')
    for ax,(n,v) in zip(axes.flat,((12,'ideal'),(16,'ideal'),(12,'coded'),(16,'coded'))):
        title(ax,('Ideal 16' if v=='ideal' else 'Switched 4')+f'    /    {n}³')
        x=np.arange(6)
        for i,h in enumerate(('h1','h2')):
            a=extract(data,held=h,n=n,view=v)
            z=[float(extract(a,band=j)[0]['mean_contribution']) for j in range(6)]
            ax.bar(x+(i-.5)*.34,z,.32,color=[BLUE,RED][i])
            ax.scatter(6+(i-.5)*.34,float(a[0]['mean_actual']),s=52,marker='D',c=[BLUE,RED][i])
        ax.axhline(0,lw=.8,color=GREY);ax.axvline(5.5,c=GREY,ls=':',lw=.8)
        ax.set_xticks(range(7),['≤ 1','1 – 10','10 – 100','> 100','Other','Residual','Total'],fontsize=9.2)
        ax.set_ylabel('Change in MSE (σ²)');ax.yaxis.set_major_locator(MaxNLocator(5))
    colorlegend(fig,['H1   /   unobserved probes','H2   /   4.6 GHz'],[BLUE,RED],y=.022)
    save(fig,'path')
def fault_curves():
    rows=extract(read(RESULTS/'faults_summary.csv'),mode='parent')
    fig,axes=plt.subplots(2,2,figsize=(12.2,7.55))
    fig.subplots_adjust(left=.084,right=.972,bottom=.17,top=.80,wspace=.245,hspace=.47)
    header(fig,'From a wrong switch state to a 3-D image',
        'Six objects    /    24 codes, four bands    /    Same injected fault prefix within object    /    Nominal terminations on both holdouts')
    labels=['Thermal L2','Nominal mid','Auto coarse','Auto mid']
    colors=[INK,RED,BLUE,TEAL];markers=['o','s','^','D']
    for j,(ax,k,label) in enumerate(zip(axes.flat,('rel_l2','iou_30','h1_sigma','h2_sigma'),
                   ('a    Projected material','b    Support at 0.30','c    Unseen probes','d    Off-band prediction'))):
        title(ax,label)
        for i,(u,m) in enumerate([('heat','base'),('mid','base'),('cool','auto'),('mid','auto')]):
            a=extract(rows,arm=u,method=m)
            y=[float(extract(a,k=t)[0][k]) for t in range(5)]
            ax.plot(np.arange(5),y,color=colors[i],marker=markers[i],mec='white',mew=.6,ms=7,
                 lw=2.4 if i==3 else 1.6,ls=('-','--',':','-')[i])
        ax.set_xticks(range(5));ax.yaxis.set_major_locator(MaxNLocator(5));ax.set_xlim(-.15,4.15)
        ax.set_ylabel(['Median relative L2','Median IoU','Median H1 (σ)','Median H2 (σ)'][j])
        if j>1:ax.set_xlabel('Incorrect codes in the training set')
    colorlegend(fig,labels,colors,markers,y=.027)
    save(fig,'imaging_faults')
def figures():
    DST.mkdir(exist_ok=True)
    spectral();safeguard();path_fig();frontier();frontier(True);fault_curves()
    for n in [12,16]:
        slices(n);volumes(n);slices(n,"extra");volumes(n,"extra")
    slices(12,"fresh");volumes(12,"fresh")
    slices(12,"four");volumes(12,"four")
    for k in (1,2,3,4):slices(12,k)
    volumes(12,4)
if __name__=='__main__':figures()
