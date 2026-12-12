"""Publication SVG with all cases and fixed views. No bitmap content."""
import os,math,itertools,json
from collections import defaultdict
from pathlib import Path
from a_score import OUT,HERE,read,TARGETS,store,prefix,METHOD,verify,WORK
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(WORK/'mpl'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,to_hex
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

DST=Path(os.environ.get('PM_A_FIGURES',HERE/'figures'))
INK='#0e283b';GREY='#536879';GRID='#dae4e9';BLUE='#255d9d';TEAL='#008371';RED='#bd4a27';PLUM='#764b91'
mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'path','font.size':10.,
  'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':GRID,'axes.labelcolor':GREY,
  'axes.titlecolor':INK,'axes.titleweight':'bold','text.color':INK,'xtick.color':GREY,'ytick.color':GREY,
  'lines.solid_capstyle':'round','lines.solid_joinstyle':'round','svg.hashsalt':'PM-P4'})
SHADES=['#0e203d','#145b82','#1f9d9d','#7ac399','#ecdd7a','#ff9b4c','#db432e']
PALETTE=LinearSegmentedColormap.from_list('pm',SHADES,256)
NAMES=('Four cubes','Eccentric shell','Hollow cube','Two cubes','Crossed bars','Graded shell')
LABELS=['Fine grid','Ideal 16   /   L2','Ideal 16   /   PM-BAE','Switched 4   /   L2','Switched 4   /   PM-BAE']
def save(fig,stem):
    fig.savefig(DST/(stem+'.svg'),metadata={'Date':None},facecolor='white')
    if os.environ.get('P4_PREVIEW'):
        d=Path(os.environ['P4_PREVIEW']);d.mkdir(exist_ok=True,parents=True)
        fig.savefig(d/(stem+'.png'),dpi=120,facecolor='white')
    plt.close(fig)
def medians():
    data=read(OUT/'a_endpoints.csv')
    def vals(n,v,a,k):return np.array([float(r[k]) for r in data if (r['n'],r['view'],r['arm'])==(str(n),v,a)])
    cols=['rel_l2','h1_sigma','h2_sigma']
    fig,axes=plt.subplots(1,3,figsize=(13,6.8),sharey=True)
    fig.subplots_adjust(left=.165,right=.98,bottom=.136,top=.78,wspace=.19)
    fig.text(.035,.936,'Material accuracy and independent wave prediction',size=18,weight='bold')
    fig.text(.035,.883,'Four training frequencies   /   70 dB   /   Six matched 3-D targets per row   /   Lower is better',color=GREY,size=11.5)
    rows=((16,'ideal'),(16,'coded'),(12,'ideal'),(12,'coded'))
    methods=[('v8_full','V8 L2',INK,'o'),('L2','L2 continued',BLUE,'s'),('scalar','Scalar variance',RED,'^'),('BAE','PM-BAE',TEAL,'D')]
    for j,(ax,key,title) in enumerate(zip(axes,cols,['Relative L2','H1   New probes  / σ','H2   4.6 GHz  / σ'])):
        ax.set_title(title,loc='left',pad=13,fontsize=12)
        ax.set_axisbelow(True);ax.grid(axis='x',color=GRID,lw=.75)
        for i,(n,v) in enumerate(rows):
            if i:ax.axhline(3.5-i,color=GRID,lw=1.5 if i==2 else .8)
            for k,(arm,short,c,m) in enumerate(methods):
                y=3-i+.285-.19*k;u=vals(n,v,arm,key);b=np.median(u)
                assert len(u)==6
                ax.plot([min(u),max(u)],[y,y],lw=.7,color=c,alpha=.48)
                ax.scatter(u,np.ones(6)*y,s=12,c=c,alpha=.33,edgecolors='none')
                ax.scatter([b],[y],s=48,c=c,marker=m,edgecolors='white',lw=.65,zorder=4)
                ax.annotate((f'{b:.3f}' if j==0 else f'{b:.2f}'),(b,y),xytext=(7,0),textcoords='offset points',
                            color=c,fontsize=8.5,ha='left',va='center',weight='bold',zorder=5,
                            bbox=dict(fc='white',ec='none',alpha=.84,pad=.3))
        ax.set_yticks([3,2,1,0],['16³ / 32³\nIdeal 16','16³ / 32³\nSwitched 4','12³ / 24³\nIdeal 16','12³ / 24³\nSwitched 4'])
        ax.tick_params(axis='y',pad=12,length=0,labelsize=11)
        ax.set_ylim(-.53,3.53)
        ax.margins(x=.13);ax.set_xlim(0,ax.get_xlim()[1]*1.06)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    handles=[Line2D([],[],ls='',marker=m,color=c,label=lab,markersize=7) for arm,lab,c,m in methods]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.028,.014),ncol=4,frameon=False,fontsize=10.5)
    fig.text(.664,.044,'Large marks show medians. Dots show all six cases.',color=GREY,fontsize=9.1)
    save(fig,'a_scores')
def transfer():
    r=read(OUT/'a_transfer.csv')
    fig,axs=plt.subplots(1,2,figsize=(11.8,5.9))
    fig.subplots_adjust(left=.1,bottom=.2,right=.97,top=.764,wspace=.32)
    fig.text(.035,.922,'How much grid error reaches the instrument and the material?',fontsize=16.5,weight='bold')
    fig.text(.035,.865,'Forecasts use the training-only L2 pilot. Each point represents one target and one acquisition.',fontsize=10.5,color=GREY)
    for ax,k1,k2,title,unit in zip(axs,['grid_actual','actual_rel_l2'],['grid_pred','local_total'],
           ['a   Training waves','b   Local material risk'],['RMS / σ','Relative L2']):
        val=np.array([[float(s[k1]),float(s[k2])] for s in r])
        hi=val.max()*1.08
        ax.plot([0,hi],[0,hi],lw=1.1,color=GREY,ls='--',zorder=1)
        for i,row in enumerate(r):
            c=BLUE if row['view']=='ideal' else TEAL
            marker='o' if row['n']=='16' else '^'
            ax.scatter(*val[i],s=51,c=c if row['n']=='16' else 'white',marker=marker,ec=c,lw=1.45,zorder=3)
        ax.set(xlim=(0,hi),ylim=(0,hi),xlabel='Observed   ·   '+unit,ylabel='Predicted   ·   '+unit)
        ax.set_title(title,loc='left',fontsize=12,pad=12)
        ax.grid(color=GRID,linewidth=.6);ax.set_axisbelow(True)
        for a in (ax.xaxis,ax.yaxis):a.set_major_locator(MaxNLocator(6))
    handles=[Line2D([],[],marker=m,ls='',mfc=c if n==16 else 'white',mec=c,mew=1.4,
                 label=f'{n}³ / {2*n}³   {name}',ms=7)
        for n,m in ((16,'o'),(12,'^')) for name,c in (('Ideal 16',BLUE),('Switched 4',TEAL))]
    handles.append(Line2D([],[],ls='--',color=GREY,label='Agreement'))
    fig.legend(handles=handles,loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.015))
    save(fig,'a_transfer')
def arrays(n,t):
    out=[]
    with np.load(store(n)/'vault'/f'{t}.npz') as v:out.append(v['x_fine'])
    for view in METHOD:
        with np.load(store(n)/'predictions'/f'{t}_70_{METHOD[view]}.npz') as x:out.append(x['x'][-1])
        with np.load(WORK/'a'/f'{prefix(n,t,view)}_BAE.npz') as x:out.append(x['x'])
    return out
def tone(v,shade=1.):
    return to_hex(np.clip(np.asarray(PALETTE(float(np.clip(v/5.5,0,1)))[:3])*shade,0,1))
def text(x,y,msg,size=15,bold=False,c=INK,anchor='middle'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{msg}</text>'
def begin(W,H,heading,n,detail):
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
      f'<title>{heading}</title>',f'<rect width="{W}" height="{H}" fill="white"/>',text(26,37,heading,25,True,anchor='start'),
      text(26,66,f'{n}³ inverse grid   /   {2*n}³ reference   /   70 dB   /   '+detail,16,c=GREY,anchor='start')]
    return s
def slices(n):
    W,H=1640,865
    s=begin(W,H,'Orthogonal sections of all six reconstructions',n,'Fixed planes for every method in a row. Values below each group give relative L2.')
    rows=read(OUT/'a_endpoints.csv')
    for j,h in enumerate(LABELS):
        x=172+j*292
        s.append(text(x+137,109,h,18,True,TEAL if j in (2,4) else INK))
        for k,w in enumerate(('YZ','XZ','XY')):s.append(text(x+45+k*92,131,w,13,c=GREY))
    for i,t in enumerate(TARGETS):
        data=arrays(n,t);y=142+i*113
        # Pick maximum integrated squared contrast on the projected reference, independent of method.
        coarse=data[0].reshape(n,2,n,2,n,2).mean((1,3,5))
        planes=[int(np.argmax((coarse**2).sum(tuple(j for j in range(3) if j!=k)))) for k in range(3)]
        s.extend([text(24,y+37,NAMES[i],16,True,anchor='start'),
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
                vv='ideal' if j<3 else 'coded';u='v8_full' if j%2 else 'BAE'
                r=next(a for a in rows if (a['n'],a['arm'],a['view'],a['target'])==(str(n),u,vv,t))
                s.append(text(x+137,y+104,format(float(r['rel_l2']),'.4f'),15,True,TEAL if j%2==0 else INK))
    s.append(text(685,850,'Real contrast   Re(εᵣ) − 1',15,True,anchor='end'))
    for i in range(220):s.append(f'<rect x="{705+2*i}" y="837" width="2.1" height="12" fill="{tone(5.5*i/219)}"/>')
    s.append(text(698,848,'0',13,anchor='end'));s.append(text(1154,848,'5.5',13,anchor='start'))
    (DST/f'a_slices_{n}.svg').write_text('\n'.join(s+['</svg>']))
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
def volumes(n):
    W,H=1260,1118
    s=begin(W,H,'Recovered support at a fixed contrast of 0.30',n,'Each number is the recovered volume divided by the reference volume.')
    for j,h in enumerate(LABELS):s.append(text(244+219*j,108,h,17,True,TEAL if j in (2,4) else INK))
    for i,t in enumerate(TARGETS):
        data=arrays(n,t);cy=189+i*164
        s.append(text(20,cy+6,NAMES[i],15,True,anchor='start'))
        if i:s.append(f'<path d="M20 {cy-68}H1238" stroke="{GRID}"/>')
        for j,X in enumerate(data):
            cx=244+j*219
            s.extend(volume(X,cx,cy,77))
            s.append(text(cx,cy+87,format(np.mean(X>=.30)/np.mean(data[0]>=.30),'.2f')+'×',15,True,TEAL if j in (2,4) else INK))
    (DST/f'a_volumes_{n}.svg').write_text('\n'.join(s+['</svg>']))
def b_volumes():
    W,H=1260,1118
    svg=begin(W,H,'Closed cavity support at a fixed contrast of 0.35',6,
        'V8, FGLS and MAP use the same six materials. Ratios refer to the fine-grid volume.').copy()
    svg[-1]=svg[-1].replace('70 dB','75 dB')
    labels=['Fine grid','Exact  /  V8','Drift  /  V8','Drift  /  FGLS','Drift  /  Joint MAP']
    for j,h in enumerate(labels):
        svg.append(text(244+219*j,108,h,17,True,TEAL if j==3 else INK))
    rows=read(HERE/'b/b_objects.csv')
    with np.load(HERE/'b/b_arrays.npz') as packet:
        keys=packet['key'].tolist();results=packet['x'];truth=packet['truth_fine']
    for i in range(6):
        data=[truth[i]]
        for c,m in [('paired_16','v8'),('switch_error_16','v8'),('switch_error_16','fgls'),('switch_error_16','joint')]:
            row=next(r for r in rows if (r['case'],r['arm'],r['i'],r['budget'])==(c,m,str(i),'work45'))
            data.append(results[keys.index(row['key'])])
            np.testing.assert_allclose(np.mean(data[-1]>=.35)/np.mean(data[0]>=.35),float(row['fine_volume_ratio']))
        cy=189+164*i
        svg.append(text(20,cy+6,f'Object {i+1:02d}',15,True,anchor='start'))
        if i:svg.append(f'<path d="M20 {cy-68}H1238" stroke="{GRID}"/>')
        for j,X in enumerate(data):
            cx=244+j*219
            svg.extend(volume(X,cx,cy,74,.35))
            svg.append(text(cx,cy+87,format(np.mean(X>=.35)/np.mean(data[0]>=.35),'.2f')+'×',15,True,TEAL if j==3 else INK))
    (DST/'b_volumes.svg').write_text('\n'.join(svg+['</svg>']))

if __name__=='__main__':
    verify();DST.mkdir(exist_ok=True,parents=True)
    medians();transfer();b_volumes()
    for n in (16,12):slices(n);volumes(n)
