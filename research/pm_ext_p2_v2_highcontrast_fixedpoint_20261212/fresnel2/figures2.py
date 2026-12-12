"""Vector and raster figures built solely from public summaries and real contrast volumes."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter, MaxNLocator
import matplotlib.pyplot as plt
from selection import CORE,ARMS,ABLATIONS,TARGETS
D=Path(__file__).resolve().parent
E=D/'evidence'
OUT=D/'figures'
OUT.mkdir(exist_ok=True)
NAMES={'TwoCubes':TARGETS[0],'CubeSpheres':TARGETS[1]}
PRIME='Port-Cayley'
COL=dict(zip(ARMS,('#3a4857','#815ab0','#409da2','#006859','#d19434','#bb4815','#bb4163','#487cac','#937325','#53636f')))
LABEL=dict(zip(ARMS,('Native LM','Matched LM','Cayley','Port-Cayley','Soft-CIE','Port-CIE',
                    'No cap','No TV','No groups','All three off')))
MARK=dict(zip(ARMS,('s','D','^','o','P','v','>','<','X','d')))
INK='#183644';MUTED='#426272';LIGHT='#bccbd1'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'axes.titlesize':10.5,'axes.labelsize':9.,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':LIGHT,
                     'pdf.fonttype':42,'axes.linewidth':.7,'xtick.major.width':.55,'ytick.major.width':.55,
                     'xtick.labelsize':8,'ytick.labelsize':8,'text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':MUTED,'ytick.color':MUTED,'axes.titleweight':'normal'})
def table(name):
    with (E/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def rows(collection,**what):return [r for r in collection if all(r[k]==v for k,v in what.items())]
def one(collection,**what):
    out=rows(collection,**what)
    assert len(out)==1,(what,len(out))
    return out[0]
def fn(collection,k,**what):return float(one(collection,**what)[k])
def series(records,k,extra=None):
    y=[float(r[k]) for r in records]
    if extra is not None:y.append(float(extra))
    return y
def line(ax,arm,x,y,**kw):
    style=dict(marker=MARK[arm],color=COL[arm],lw=1.62 if arm==PRIME else 1.22,
               ms=5.1 if arm==PRIME else 4.4,mec='white',mew=.56,zorder=5 if arm==PRIME else 3)
    style.update(kw)
    ax.plot(x,y,**style)
def handles(which):
    return [Line2D([],[],marker=MARK[a],color=COL[a],lw=1.45,ms=5.8,
                   mec='white',mew=.52,label=LABEL[a]) for a in which]
def style(ax,letter,title,ylabel=None,pct=False,grid='y'):
    ax.set_title(r'$\bf{('+letter+r')}$  '+title,loc='left',pad=8.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.6,pad=3.)
    ax.grid(axis=grid,color=LIGHT,alpha=.64,lw=.55)
    if pct:ax.yaxis.set_major_formatter(PercentFormatter(1.,decimals=1))
    if ylabel:ax.set_ylabel(ylabel)
def save(fig,name):
    for suffix in ['pdf','png']:
        fig.savefig(OUT/(name+'.'+suffix),bbox_inches='tight',dpi=265,pad_inches=.07,facecolor='white')
    plt.close(fig)

def transfer():
    points=table('trace');curves=table('training');freq=table('spectrum')
    final=table('summary');old=table('history')
    fig,axes=plt.subplots(2,3,figsize=(12.25,6.48),gridspec_kw={'width_ratios':(1.10,1.10,.86)})
    for r,t in enumerate(NAMES):
        left,mid,right=axes[r]
        for j,(ax,label) in enumerate(zip(axes[r],('PP at accepted audits','Held TP at checkpoints','Final TP by frequency'))):
            style(ax,'abcdef'[r*3+j],label,t+'     /     relative error' if not j else None,True)
        base=fn(old,'out_tp_rel',target=t,origin='V8',arm='dbim_continuation')
        mid.axhline(base,color=MUTED,ls=(0,(5,3)),lw=1.05,zorder=2)
        for a in CORE:
            h=[e for e in rows(curves,target=t,arm=a,n='24',accepted='True') if e['substage']!='seed']
            s=one(final,target=t,arm=a)
            upper=min(float(s['wall']),210.)
            xx=series(h,'wall',upper);yy=series(h,'fit',h[-1]['fit'])
            line(left,a,xx,yy,drawstyle='steps-post',markevery=[len(h)-1],ms=5.)
            trace=[e for e in rows(points,target=t,arm=a) if e['phase']!='seed']
            x=series(trace,'wall');y=series(trace,'rel')
            line(mid,a,x,y)
            if upper>x[-1]:mid.plot([x[-1],upper],[y[-1]]*2,lw=.9,color=COL[a],ls=(0,(2,1)))
            z=sorted(rows(freq,target=t,arm=a,group='out_tp'),key=lambda e:int(e['f_MHz']))
            line(right,a,np.asarray(series(z,'f_MHz'))/1000,series(z,'rel'))
        for ax in [left,mid]:
            ax.set_xlim(0,214)
            ax.set_xticks([0,40,80,120,160,210])
            if r:ax.set_xlabel('Solver time (s)')
        right.set_xlim(7.445,8.055)
        right.set_xticks([7.5,7.75,8.0])
        if r:right.set_xlabel('Frequency (GHz)')
    legend=handles(CORE)+[Line2D([],[],color=MUTED,ls='--',lw=1.,label='V8 LM, pooled TP')]
    fig.legend(handles=legend,ncol=7,frameon=False,loc='upper center',bbox_to_anchor=(.524,.997),
               handlelength=2.1,handletextpad=.5,columnspacing=1.55,fontsize=8.7)
    fig.subplots_adjust(left=.083,right=.994,bottom=.092,top=.888,hspace=.37,wspace=.305)
    save(fig,'transfer')

def mechanism():
    traces=table('trace');peers=table('matched');ends=table('summary')
    fig,axes=plt.subplots(2,3,figsize=(12.1,6.4),gridspec_kw={'width_ratios':(.93,1.03,1.)})
    for i,t in enumerate(NAMES):
        a,b,c=axes[i]
        style(a,'ad'[i],'Held TP after calibration',t+'     /     relative error',True)
        style(b,'be'[i],'Effect of the reference',grid='y')
        style(c,'cf'[i],'Effect of added priors',grid='x')
        for arm in (PRIME,*ABLATIONS):
            z=rows(traces,target=t,arm=arm,phase='bounded')
            line(a,arm,series(z,'index'),series(z,'rel'))
        a.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
        b.axhline(0,color=MUTED,lw=.95)
        for method,compare,color,label,shape in [('Port-Cayley','Cayley',COL[PRIME],'Cayley','o'),
                                                 ('Port-CIE','Soft-CIE',COL['Port-CIE'],'CIE','v'),
                                                 ('Port-Cayley','LM',COL['LM'],'Matched LM','D')]:
            z=rows(peers,target=t,method=method,reference=compare)
            b.plot(series(z,'index'),100*np.asarray(series(z,'delta_tp')),color=color,marker=shape,
                   mec='white',mew=.48,ms=4.8,lw=1.35,label=label)
        b.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
        b.set_ylabel('Δ TP error (percentage points)')
        if i==0:
            b.legend(loc='best',frameon=True,framealpha=.94,edgecolor='none',fontsize=7.9,
                     borderpad=.35,labelspacing=.3,handletextpad=.45)
        c.axvline(0,color=MUTED,lw=.95)
        names=[]
        for j,arm in enumerate(ABLATIONS):
            x=fn(ends,'out_tp_rel',target=t,arm=arm)-fn(ends,'out_tp_rel',target=t,arm=PRIME)
            z=rows(peers,target=t,method=PRIME,reference=arm)
            common=z[-1]
            delta=-float(common['delta_tp'])
            c.plot(np.array([x,delta])*100,[j]*2,lw=1.3,color=COL[arm])
            c.plot([delta*100],[j],marker='o',ms=6.2,mfc='white',mec=COL[arm],mew=1.1)
            c.plot([x*100],[j],marker='D',ms=5.1,color=COL[arm],mec='white',mew=.48)
            names.append(LABEL[arm]+'   k='+common['index'])
        c.set_yticks(np.arange(len(names)),names)
        c.set_ylim(3.57,-.57)
        c.margins(x=.15)
        if i:
            for ax in [a,b]:ax.set_xlabel('Accepted update index')
            c.set_xlabel('Omission − full (percentage points)')
    legend=handles([PRIME,*ABLATIONS])+[Line2D([],[],ls='',marker='o',mfc='white',mec=INK,ms=6,label='At common k'),
                   Line2D([],[],ls='',marker='D',mfc=INK,mec=INK,ms=4.8,label='At stop')]
    fig.legend(handles=legend,ncol=7,loc='upper center',bbox_to_anchor=(.522,.996),frameon=False,fontsize=8.5,
               handlelength=2.,columnspacing=1.6,handletextpad=.6)
    fig.subplots_adjust(left=.084,right=.989,top=.885,bottom=.084,hspace=.4,wspace=.5)
    save(fig,'mechanism')

def sensitivity():
    direct=table('directions');fine=table('fine48')
    fig,axes=plt.subplots(2,3,figsize=(12.0,6.35),gridspec_kw={'width_ratios':(1.,1.,1.15)})
    for i,t in enumerate(NAMES):
        a,b,c=axes[i]
        for k,(ax,field,label) in enumerate([(a,'TP-Tx','81 transmitter directions'),(b,'Rx','36 receiver angles')]):
            style(ax,'abcdef'[3*i+k],label,t+'     /     fraction of directions' if k==0 else None,True)
            ax.yaxis.set_major_formatter(PercentFormatter(1.,0))
            for arm in CORE:
                z=rows(direct,kind=field,arm=arm,target=t)
                rel=np.sort(series(z,'relative'))
                line(ax,arm,100*rel,np.arange(1,len(z)+1)/len(z),drawstyle='steps-post',
                     markevery=[round(len(z)*.5)-1],ms=4.8)
            ax.set_ylim(-.02,1.02)
            if i:ax.set_xlabel('Relative TP error (%)')
        style(c,'cf'[i],'Same material, two readout grids',grid='x')
        for j,arm in enumerate(CORE):
            item=one(fine,arm=arm,target=t)
            p=100*float(item['rel24']);q=100*float(item['rel48'])
            c.plot([p,q],[j]*2,color=COL[arm],lw=1.5)
            c.plot(p,j,marker='o',mfc='white',mec=COL[arm],mew=1.1,ms=6.5)
            c.plot(q,j,marker='D',mfc=COL[arm],mec='white',mew=.5,ms=5.3)
        c.margins(x=.1)
        c.set_yticks(range(len(CORE)),[LABEL[z] for z in CORE])
        c.set_ylim(len(CORE)-.45,-.56)
        if i:c.set_xlabel('Pooled TP error (%)')
    legend=handles(CORE)+[Line2D([],[],ls='',marker='o',ms=6,mfc='white',mec=INK,label='24³'),
                          Line2D([],[],ls='',marker='D',ms=4.8,color=INK,label='48³')]
    fig.legend(handles=legend,ncol=8,loc='upper center',bbox_to_anchor=(.522,.996),frameon=False,fontsize=8.6,
               handlelength=1.9,columnspacing=1.55,handletextpad=.5)
    fig.subplots_adjust(left=.079,right=.988,top=.884,bottom=.085,hspace=.39,wspace=.38)
    save(fig,'sensitivity')


def project(x):
    """Project only the exposed voxel faces seen from +x, +y, +z."""
    occupied=x>=.5
    faces=[];shades=[]
    for axis,color in enumerate(('#2a546a','#3d8fa0','#94c6cc')):
        v=np.roll(occupied,-1,axis=axis)
        edge=[slice(None)]*3
        edge[axis]=-1
        v[tuple(edge)]=False
        ids=np.argwhere(occupied&~v)
        base=np.zeros((4,3))
        base[:,axis]=1
        base[:,(axis+1)%3]=[0,1,1,0]
        base[:,(axis+2)%3]=[0,0,1,1]
        faces.append(ids[:,None,:]+base)
        shades.extend([color]*len(ids))
    voxels=np.concatenate(faces)*(160./24)-80.
    azimuth,elevation=np.deg2rad((32.,24.))
    across=np.array([-np.sin(azimuth),np.cos(azimuth),0.])
    to_eye=np.array([np.cos(azimuth)*np.cos(elevation),np.sin(azimuth)*np.cos(elevation),np.sin(elevation)])
    up=np.cross(to_eye,across)
    order=np.argsort(voxels.mean(axis=1)@to_eye,kind='stable')
    return voxels[order]@np.stack([across,up],axis=1),np.asarray(shades)[order]

def slices(t,omit=False):
    code=NAMES[t]
    cases=(PRIME,*ABLATIONS) if omit else CORE
    names=('Nominal',*cases)
    summary=table('summary')
    mm=[float(one(table('slices'),target=t,arm=PRIME,axis=a)['mm']) for a in 'xyz']
    with np.load(E/'materials.npz') as z:
        volumes={'Nominal':z[code+'_ref'],**{a:z[code+'_second_'+a] for a in ARMS}}
        frac=[z[code+'_ref'+str(k)] for k in range(3)]
        lines=[z[code+'_line'+str(k)] for k in range(3)]
    support={k:project(x) for k,x in volumes.items()}
    all_faces=np.concatenate([f.reshape(-1,2) for f,c in support.values()])
    center=(all_faces.min(axis=0)+all_faces.max(axis=0))/2
    radius=max(np.ptp(all_faces,axis=0))*.566
    n=len(names)
    h=1.6*n+1.18
    fig=plt.figure(figsize=(8.7,h))
    gs=fig.add_gridspec(n,4,left=.185,right=.993,top=1-.62/h,bottom=.75/h,hspace=.094,wspace=.055)
    schema=PowerNorm(.5,1.,8.,clip=True)
    colors=mpl.colormaps['viridis']
    for row,name in enumerate(names):
        x=volumes[name]
        for ax,plane in enumerate(mm):
            panel=fig.add_subplot(gs[row,ax])
            k=int(np.floor((plane+80.)*24./160.))
            image=frac[ax] if row==0 else np.take(x,k,axis=ax)
            panel.imshow(1+image.T,origin='lower',extent=(-80,80,-80,80),interpolation='nearest',
                         cmap=colors,norm=schema,aspect='equal')
            panel.contour(lines[ax].T,[.5],origin='lower',extent=(-80,80,-80,80),linewidths=.58,
                          colors='white',linestyles='--')
            panel.set_xticks([-60,0,60],['−60','0','60'] if row==n-1 else [])
            panel.set_yticks([-60,0,60],['−60','0','60'] if ax==0 else [])
            if row==0:panel.set_title(f"{'xyz'[ax]} = {plane:g} mm",fontsize=9.5,pad=5)
            if row==n-1:
                panel.set_xlabel(['y (mm)','x (mm)','x (mm)'][ax],fontsize=8.,labelpad=1)
                panel.text(.055,.91,'zzy'[ax],transform=panel.transAxes,color='white',fontsize=7.5)
            panel.tick_params(length=1.8,pad=2.,labelsize=7.1)
            for spine in panel.spines.values():spine.set_visible(False)
            if not ax:
                if row:
                    rec=one(summary,target=t,arm=name)
                    info=f"χ error {100*float(rec['real_contrast_relative_l2']):.1f}%\nIoU {float(rec['iou_in_box']):.3f}"
                else:info='24³ cells\n160 mm box'
                panel.text(-.24,.63,LABEL.get(name,name),transform=panel.transAxes,ha='right',va='center',fontsize=9.5)
                panel.text(-.24,.38,info,transform=panel.transAxes,ha='right',va='center',fontsize=7.9,
                           color=MUTED,linespacing=1.42)
        ax=fig.add_subplot(gs[row,3])
        polys,col=support[name]
        if len(polys):ax.add_collection(PolyCollection(polys,closed=True,facecolors=col,edgecolors=col,linewidth=.16))
        ax.set_aspect('equal')
        ax.set_xlim(center[0]-radius,center[0]+radius)
        ax.set_ylim(center[1]-radius,center[1]+radius)
        ax.axis('off')
        if row==0:
            ax.set_title('Support   χ ≥ 0.5',fontsize=9.5,pad=5)
            x0=center[0]+.88*radius
            y0=center[1]-.92*radius
            ax.plot([x0-20,x0],[y0,y0],lw=1.3,color=INK)
            ax.text(x0-10,y0+.07*radius,'20 mm',ha='center',fontsize=6.8)
    fig.text(.028,1-.205/h,t+'    /    '+('Prior omissions' if omit else 'Main comparison'),
             weight='bold',va='center',fontsize=10.7)
    barax=fig.add_axes([.246,.258/h,.597,.094/h])
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=schema,cmap=colors),cax=barax,orientation='horizontal',
                     ticks=[1,1.25,1.5,2,3,5,8])
    bar.set_label('Relative permittivity in slices',fontsize=8.5,labelpad=2.)
    bar.ax.tick_params(labelsize=7.6,length=1.6)
    save(fig,t+('_omissions' if omit else '_core'))

def calibration():
    h=table('probe');pilot=table('pilot')
    chosen=json.loads((E/'choice.json').read_text())['scale']
    fig,axes=plt.subplots(1,3,figsize=(11.,3.15))
    for j,(ax,label,y) in enumerate(zip(axes,['Sparse PP probe','Upper tail','Angular validation'],
                                    ['Total contrast / initial mass','Mass-weighted Q90 of χ','Held PP error'])):
        style(ax,'abc'[j],label,y,j==2)
        if j<2:
            ax.set_xlabel('Accepted update index')
            ax.set_xticks(range(7))
        else:
            ax.axvline(chosen,color=MUTED,lw=.91,ls=(0,(3,2)))
            ax.set_xticks([.8,1.,1.25])
            ax.set_xlim(.758,1.295)
            ax.set_xlabel('Cap multiplier')
    for i,(t,code) in enumerate(NAMES.items()):
        z=rows(h,target=t)
        p=rows(pilot,target=code)
        args=dict(lw=1.58,ms=5.9,mec='white',mew=.55,color=('#00746a','#b95522')[i],
                  marker=('o','D')[i],label=t)
        axes[0].plot(series(z,'step'),np.asarray(series(z,'mass'))/float(z[0]['mass']),**args)
        axes[1].plot(series(z,'step'),series(z,'q90'),**args)
        axes[2].plot(series(p,'scale'),series(p,'validate'),**args)
    axes[0].legend(frameon=False,loc='upper left',fontsize=8)
    fig.subplots_adjust(left=.071,right=.993,top=.883,bottom=.158,wspace=.33)
    save(fig,'calibration')

def eigenspectra():
    data=table('radii')
    fig,axes=plt.subplots(2,3,figsize=(10.4,6.76))
    with np.load(E/'eigenvalues.npz') as z:
        for i,(name,t) in enumerate(NAMES.items()):
            entry=one(data,target=t)
            for j,key in enumerate(('Born','CIE','DR_support')):
                a=axes[i,j]
                kind={'Born':'Born','CIE':'CIE','DR_support':'DR on support'}[key]
                style(a,'abcdef'[3*i+j],kind)
                a.set_aspect('equal',adjustable='box')
                theta=np.linspace(0,2*np.pi,361)
                a.plot(np.cos(theta),np.sin(theta),color=MUTED,lw=.92,ls=(0,(3,2)),zorder=2)
                texts=[]
                for mode,label,color in [('open','Open',COL['LM']),('loaded','Loaded',COL[PRIME])]:
                    values=z[t+'_'+mode+'_'+key]
                    a.scatter(values.real,values.imag,marker='o' if mode=='open' else '+',s=5.2,
                              alpha=.68,facecolors='none' if mode=='open' else color,edgecolors=color if mode=='open' else None,
                              linewidth=.58,zorder=3 if mode=='open' else 4)
                    texts.append(label+'  '+format(float(entry[mode+'_rho_'+key]),'.4f'))
                a.axhline(0,color=LIGHT,lw=.58,zorder=0)
                a.axvline(0,color=LIGHT,lw=.58,zorder=0)
                a.xaxis.set_major_locator(MaxNLocator(nbins=5))
                a.yaxis.set_major_locator(MaxNLocator(nbins=5))
                a.margins(x=.08,y=.09)
                if j==0:a.set_ylabel(name+'     /     Im λ')
                a.set_xlabel('     '.join(texts),labelpad=4,fontsize=8.1)
                a.grid(False)
    key=[Line2D([],[],marker='o',ms=5,ls='',mfc='none',mec=COL['LM'],label='Open'),
         Line2D([],[],marker='+',ms=6,ls='',color=COL[PRIME],label='Loaded'),
         Line2D([],[],color=MUTED,ls='--',lw=.9,label='Unit circle')]
    fig.legend(handles=key,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.51,.996),
               columnspacing=2.,handletextpad=.66)
    fig.subplots_adjust(left=.07,right=.994,top=.891,bottom=.07,hspace=.40,wspace=.19)
    save(fig,'radii')

def forward():
    series0=table('forward')
    fig,axes=plt.subplots(2,3,figsize=(11.8,6.5),sharex=True)
    markers=['s','^','o']
    colors=[COL['Port-CIE'],COL['LM'],COL[PRIME]]
    for i,(nm,t) in enumerate(NAMES.items()):
        for j,(metric,title) in enumerate([('residual','Original VIE residual'),('current','Current error'),
                                           ('pp_error','PP error vs. exact solution')]):
            a=axes[i,j]
            style(a,'abcdef'[i*3+j],title,nm+'     /     relative error' if not j else None)
            a.set_xscale('symlog',linthresh=2,base=2)
            a.set_yscale('log')
            a.set_xlim(-.06,545)
            a.set_xticks([0,2,8,32,128,512],['0','2','8','32','128','512'])
            a.axhline(1.e-5,color=MUTED,ls=(0,(4,3)),lw=.74,zorder=1)
            for h,kind in enumerate(['Born','CIE','DR_support']):
                for side in ('open','loaded'):
                    seq=rows(series0,target=t,source='0',side=side,method=kind)
                    x=series(seq,'step');y=np.maximum(series(seq,metric),1.e-17)
                    style0=dict(lw=1.55,ls='-',marker=markers[h],markevery=[len(x)-1],ms=4.9,mec='white',mew=.5,
                                color=colors[h],zorder=3)
                    if side=='open':
                        style0.update(lw=1.,ls=(0,(2,2)),marker=markers[h],mfc='white',mec=colors[h],ms=4.8,
                                      mew=.9,zorder=4,markevery=sorted(set(min(len(x)-1,q) for q in (2,8,32,128,512))))
                    a.plot(x,y,**style0)
            a.set_ylim(1.e-17,2.e10)
            a.set_yticks([10.**k for k in (9,5,1,-3,-7,-11,-15)])
            if i:a.set_xlabel('Forward iteration')
    legend=[Line2D([],[],lw=1.7,marker=s,ms=5,color=c,label=k) for k,c,s in
            zip(('Born','CIE','DR on support'),colors,markers)]+[
            Line2D([],[],ls='--',lw=1.,marker='o',mfc='white',ms=5,color=INK,label='Open'),
            Line2D([],[],lw=1.55,marker='o',color=INK,ms=5,label='Loaded'),
            Line2D([],[],lw=.8,ls=(0,(4,3)),color=MUTED,label='10⁻⁵')]
    fig.legend(handles=legend,ncol=6,frameon=False,loc='upper center',bbox_to_anchor=(.52,.996),
               columnspacing=2.1,handletextpad=.61)
    fig.subplots_adjust(left=.077,right=.992,top=.888,bottom=.091,hspace=.30,wspace=.22)
    save(fig,'forward')

def stages():
    h=table('trace')
    old=table('history')
    fig,axes=plt.subplots(2,3,figsize=(11.9,6.3))
    active=('Native','Port-Cayley','NoCap','Plain')
    for i,t in enumerate(NAMES):
        boot=rows(h,target=t,phase='seed',arm='LM')
        for j,(key,title) in enumerate([('fit','PP fit'),('rel','Held TP'),('real_contrast_relative_l2','Contrast error')]):
            a=axes[i,j]
            style(a,'abcdef'[3*i+j],title,t+'     /     relative error' if not j else None,True)
            control=one(old,target=t,origin='V8',arm='dbim_continuation')
            vk='out_tp_rel' if key=='rel' else key
            a.axhline(float(control[vk]),color=MUTED,lw=.95,ls=(0,(4,3)),zorder=1)
            a.axvspan(0.,3.,color='#e5eff1',zorder=0)
            for method in active:
                entries=rows(h,target=t,arm=method)
                if method=='Native':
                    x=series(entries,'index');y=series(entries,key)
                else:
                    entries=entries[1:]
                    x=series(boot,'index')+[3+float(z['index']) for z in entries]
                    y=series(boot,key)+series(entries,key)
                line(a,method,x,y)
            a.set_xlim(-.25,19.45)
            a.set_xticks([0,3,6,9,12,15,19])
            if i:a.set_xlabel('Accepted fine-grid updates')
    legend=handles(active)+[Line2D([],[],label='V8 LM',color=MUTED,ls='--',lw=.95)]
    fig.legend(handles=legend,ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.52,.996),
               columnspacing=2.,handletextpad=.61)
    fig.subplots_adjust(left=.082,right=.99,bottom=.092,top=.887,hspace=.32,wspace=.29)
    save(fig,'semiconvergence')

if __name__=='__main__':
    calibration()
    stages()
    forward()
    eigenspectra()
    transfer()
    mechanism()
    sensitivity()
    for item in NAMES:
        slices(item,False)
        slices(item,True)

