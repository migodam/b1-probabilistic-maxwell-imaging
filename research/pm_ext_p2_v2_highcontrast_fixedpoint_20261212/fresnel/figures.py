"""Vector publication figures reconstructed from public aggregate tables and material volumes."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.ticker import PercentFormatter,MaxNLocator,FixedLocator,FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import PowerNorm
HERE=Path(__file__).resolve().parent
D=HERE/'evidence'
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
TARGETS=('TwoCubes','CubeSpheres')
DATA={'TwoCubes':('target-01',(12.5,-12.5,37.5)),'CubeSpheres':('target-03',(0.,0.,15.9))}
ARMS=('Native','LM','Cayley','Port-Cayley','Soft-CIE','Port-CIE','FFT-CIE-I','FFT-air')
H1=ARMS[1:6]
COL=dict(zip(ARMS,('#31434d','#6a4b90','#54afa3','#006e66','#e9ab63','#ca541e','#4475a6','#9a5268')))
LABEL=dict(zip(ARMS,('Native LM','Sparse LM','Cayley','Port-Cayley','Soft-CIE','Port-CIE','FFT-I warm','FFT-I air')))
LABEL.update(ref='Nominal',dbim_continuation='V8 LM')
MARK=dict(zip(ARMS,('d','s','^','o','P','v','^','h')))
INK='#102f3d';MUTED='#577281';RULE='#bccad0';FAINT='#eff4f5'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':RULE,
                     'pdf.fonttype':42,'axes.linewidth':.7,'xtick.major.width':.55,'ytick.major.width':.55,
                     'xtick.labelsize':8,'ytick.labelsize':8,'text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':MUTED,'ytick.color':MUTED,'axes.titleweight':'normal'})
def load(stem):
    with (D/(stem+'.csv')).open() as stream:return list(csv.DictReader(stream))
def select(rows,**keys):return [r for r in rows if all(r[k]==v for k,v in keys.items())]
def unique(rows,**keys):
    matches=select(rows,**keys)
    assert len(matches)==1,keys
    return matches[0]
def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=275,bbox_inches='tight',pad_inches=.085,facecolor='white')
    plt.close(fig)
def decorate(ax,title,letter):
    ax.set_title(r'$\bf{('+letter+r')}$  '+title,loc='left',pad=9)
    ax.tick_params(length=2.5,pad=3)
    ax.grid(axis='y',lw=.5,color=RULE,alpha=.62)
    ax.set_axisbelow(True)
def line(a,arm,x,y,kind=None,**kw):
    props=dict(lw=1.4,ms=3.9,marker=MARK[arm],color=COL[arm],mec='white',mew=.48)
    if kind=='trial':props.update(ls=':',mfc='white',mec=COL[arm],mew=.9,lw=.9)
    props.update(kw)
    a.plot(x,y,**props)
def handles(arms):
    return [Line2D([],[],marker=MARK[a],lw=1.5,ms=5,color=COL[a],mec='white',mew=.5,label=LABEL[a]) for a in arms]
def transfer():
    summary=load('summary');old=load('historical');traj=load('held_trajectory')
    tones=load('held_by_frequency');updates=load('training')
    trace=load('matched_steps')
    selected=('Native','LM','Port-Cayley','Port-CIE','FFT-CIE-I','FFT-air')
    fig,ax=plt.subplots(2,3,figsize=(12.4,6.4))
    for row,t in enumerate(TARGETS):
        past=float(unique(old,target=t,arm='dbim_continuation')['out_tp_rel'])
        a,b,c=ax[row]
        for k,title in enumerate(('Audited PP fit','Blind TP checkpoints','TP spectrum')):
            decorate(ax[row,k],title,'abcdef'[3*row+k])
        b.axhline(past,ls='--',color=MUTED,lw=.95,zorder=0)
        for arm in selected:
            train=[r for r in select(updates,target=t,phase='first',arm=arm,n='24',accepted='True') if r['fit']]
            last=unique(summary,target=t,phase='first',arm=arm)
            xx=[0]+[float(r['wall']) for r in train]
            yy=[1]+[float(r['fit']) for r in train]
            if float(last['wall'])>xx[-1]:
                xx.append(min(210,float(last['wall'])));yy.append(yy[-1])
            line(a,arm,xx,yy,lw=1.35,drawstyle='steps-post',markevery=[max(0,len(xx)-2)],ms=4.8)
            points=sorted(select(traj,target=t,arm=arm),key=lambda s:float(s['wall']))
            if arm=='Native':
                points=[dict(r,out_tp_rel=r['rel']) for r in select(trace,phase='first',target=t,arm=arm)]
            if arm.startswith('FFT-'):
                pts=[q for q in points if q['point']!='final']
                if pts:line(b,arm,[float(r['wall']) for r in pts],[float(r['out_tp_rel']) for r in pts],kind='trial')
                line(b,arm,[float(last['best_s'])],[float(last['out_tp_rel'])],ms=5.1)
            else:line(b,arm,[float(r['wall']) for r in points],[float(r['out_tp_rel']) for r in points])
        c.axvspan(7.375,8.095,color='#f9e8d8',alpha=.78,lw=0)
        c.axvline(5.25,color=RULE,ls=':',lw=.8)
        for arm in ('dbim_continuation','Native','LM','Port-Cayley','Port-CIE'):
            phase='archive' if arm=='dbim_continuation' else 'first'
            p=[r for r in select(tones,target=t,arm=arm,phase=phase) if r['group'] in ('cross_only','in_tp','out_tp')]
            p=sorted(p,key=lambda r:int(r['f_MHz']))
            assert len(p)==17,(arm,t,len(p))
            x=[int(r['f_MHz'])/1000 for r in p]; y=[float(r['rel']) for r in p]
            if phase=='archive':c.plot(x,y,color=MUTED,ls='--',lw=1.1)
            else:line(c,arm,x,y,ms=3.6)
        for axis in (a,b):
            axis.set_xlim(-2,213);axis.set_xticks([0,50,100,150,210])
            if row:axis.set_xlabel('Fit wall time (s)')
        a.set_yscale('log')
        a.set_ylim(.075,1.125);a.set_yticks([.1,.2,.3,.5,.75,1])
        a.minorticks_off();a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        a.set_ylabel(t+'   /   relative error',weight='normal')
        b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));b.yaxis.set_major_locator(MaxNLocator(5))
        b.margins(y=.1)
        c.set_xlim(3.95,8.08);c.set_xticks([4,5,6,7,8])
        c.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));c.yaxis.set_major_locator(MaxNLocator(5))
        if row:c.set_xlabel('Frequency (GHz)')
    legend=handles(selected)+[Line2D([],[],ls='--',lw=1.15,color=MUTED,label='V8 continuation')]
    fig.legend(handles=legend,frameon=False,ncol=7,loc='upper center',bbox_to_anchor=(.5,1.006),
               columnspacing=1.28,handletextpad=.43,fontsize=8.6)
    fig.subplots_adjust(left=.083,right=.989,wspace=.28,hspace=.36,top=.86,bottom=.105)
    save(fig,'fresnel_transfer')
def checkpoints():
    raw=load('matched_steps')
    bench=load('historical')
    fig,axes=plt.subplots(2,2,figsize=(9.5,6.45))
    steps=[0,3,6,12,20]
    for j,t in enumerate(TARGETS):
        ref=float(unique(bench,target=t,arm='dbim_continuation')['out_tp_rel'])
        bounds=[float(r['rel']) for r in select(raw,target=t)]+[ref]
        dy=max(bounds)-min(bounds)
        for k,phase in enumerate(('first','h1')):
            a=axes[j,k]
            decorate(a,'First campaign' if not k else 'Additional gradient prior','abcd'[2*j+k])
            a.axhline(ref,color=MUTED,lw=.9,ls='--',zorder=0)
            a.axvspan(4.64,6.08,fc=FAINT,zorder=-5,lw=0)
            a.set_xlim(-.21,6.08);a.set_ylim(min(bounds)-.09*dy,max(bounds)+.1*dy)
            a.set_xticks([0,1,2,3,4,5.36],['0','3','6','12','20','Selected'])
            a.yaxis.set_major_formatter(PercentFormatter(1,decimals=1));a.yaxis.set_major_locator(MaxNLocator(5))
            if not k:a.set_ylabel(t+'  /  TP error')
            if j:a.set_xlabel('Accepted fine-grid updates')
            names=('Native',)+H1 if not k else H1
            for i,arm in enumerate(names):
                rows=select(raw,target=t,phase=phase,arm=arm)
                fixed=[r for r in rows if int(r['index']) in steps]
                xx=[steps.index(int(r['index'])) for r in fixed]
                yy=[float(r['rel']) for r in fixed]
                line(a,arm,xx,yy,ls='--' if arm in ('Cayley','Soft-CIE') else '-',ms=5.45,lw=1.35)
                end=unique(rows,final='True')
                line(a,arm,[5.36+(i-(len(names)-1)/2)*.19],[float(end['rel'])],ms=6.3)
    legend=handles(('Native',)+H1)+[Line2D([],[],color=MUTED,ls='--',lw=.95,label='V8 LM')]
    fig.legend(handles=legend,ncol=7,frameon=False,loc='upper center',bbox_to_anchor=(.515,1.002),
               fontsize=8.4,columnspacing=.98,handletextpad=.43)
    fig.subplots_adjust(left=.107,right=.985,bottom=.1,top=.862,hspace=.36,wspace=.23)
    save(fig,'fresnel_checkpoints')

def feedback():
    table=load('feedback_delta')
    fig,axs=plt.subplots(2,4,figsize=(11.8,5.0),gridspec_kw={'width_ratios':(1,1,1.12,1.18)})
    for i,t in enumerate(TARGETS):
        records=select(table,target=t)
        names=[('H¹  ' if r['phase']=='h1' else '')+r['arm'] for r in records]
        for j,(key,title) in enumerate([('delta_3','Step 3'),('delta_6','Step 6'),('delta_terminal','Selected'),
                                       ('Rx_wins_fraction','Directions improved')]):
            a=axs[i,j]
            a.set_ylim(3.58,-.56)
            a.set_yticks(range(4),names if not j else [])
            a.tick_params(length=0,pad=4)
            a.spines['left'].set_visible(False)
            a.axhspan(1.5,3.58,color=FAINT,lw=0)
            if i==0:a.set_title(title,fontsize=10.3,pad=9)
            if not j:a.set_ylabel(t,weight='bold',labelpad=8)
            if j<3:
                lim=((-0.12,.83),(-1.35,2.88),(-5.7,4.1))[j]
                a.set_xlim(lim);a.axvline(0,color=MUTED,ls='--',lw=.8)
                a.set_xticks(((0,.2,.4,.6),(-1,0,1,2),(-4,-2,0,2,4))[j])
                for y,row in enumerate(records):
                    x=float(row[key])*100.
                    hue='#00796f' if x<0 else '#be5032'
                    a.plot([0,x],[y,y],lw=2.3,color=hue)
                    a.scatter([x],[y],s=30,edgecolors='white',linewidths=.6,c=hue,zorder=4)
                    a.annotate(f'{x:+.2f}',(x,y),xytext=((5 if x>=0 else -5),0),textcoords='offset points',
                               fontsize=7.6,va='center',ha='left' if x>=0 else 'right',color=hue)
            else:
                a.set_xlim(-.02,1.02);a.set_xticks([0,.25,.5,.75,1])
                a.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                a.axvline(.5,color=RULE,ls='--',lw=.8)
                for y,q in enumerate(records):
                    rx=float(q['Rx_wins_fraction']);tx=float(q['TP-Tx_wins_fraction'])
                    a.plot([tx,rx],[y,y],color=RULE,lw=2)
                    a.scatter([tx],[y],marker='o',color='#614999',s=32,edgecolors='white',linewidths=.45,zorder=3)
                    a.scatter([rx],[y],marker='s',color='#347eab',s=28,edgecolors='white',linewidths=.45,zorder=4)
    fig.text(.451,.036,'Change in TP error with feedback (percentage points)',ha='center',fontsize=9.0)
    fig.text(.884,.036,'At selection',ha='center',fontsize=9.0)
    legend=[Line2D([],[],color='#00796f',marker='o',label='Lower error'),
            Line2D([],[],color='#be5032',marker='o',label='Higher error'),
            Line2D([],[],color='#614999',marker='o',ls='none',label='81 transmit directions'),
            Line2D([],[],color='#347eab',marker='s',ls='none',label='36 receiver azimuths')]
    fig.legend(handles=legend,ncol=4,loc='upper center',frameon=False,bbox_to_anchor=(.55,1.003),fontsize=8.8)
    fig.subplots_adjust(left=.156,right=.981,wspace=.165,hspace=.255,top=.823,bottom=.157)
    save(fig,'fresnel_feedback')

def compare():
    rows=load('summary');hist=load('historical')
    fields=('out_tp_rel','out_pp_rel','real_contrast_relative_l2','iou_in_box')
    titles=('Out-of-band TP ↓','Out-of-band PP ↓','Contrast error ↓','Volume IoU ↑')
    fig,axs=plt.subplots(2,4,figsize=(12.4,7.0))
    for row,t in enumerate(TARGETS):
        archived=unique(hist,target=t,arm='dbim_continuation')
        for col,(k,title) in enumerate(zip(fields,titles)):
            a=axs[row,col];a.tick_params(length=0,pad=4)
            for i,arm in enumerate(ARMS):
                if i%2==0:a.axhspan(i-.5,i+.5,color=FAINT,zorder=-5,lw=0)
                u=float(unique(rows,phase='first',arm=arm,target=t)[k])
                if arm in H1:
                    v=float(unique(rows,phase='h1',arm=arm,target=t)[k])
                    a.plot([u,v],[i,i],color=COL[arm],lw=1.6,zorder=1)
                    a.scatter([v],[i],c=COL[arm],s=35,marker='s',edgecolors='white',lw=.55,zorder=3)
                a.scatter([u],[i],edgecolors=COL[arm],facecolors='white',marker='o',s=23,lw=1.2,zorder=4)
            a.axvline(float(archived[k]),ls='--',lw=.95,color=MUTED)
            a.set_yticks(np.arange(len(ARMS)),[LABEL[a] for a in ARMS] if not col else [])
            a.set_ylim(len(ARMS)-.5,-.5)
            all_values=[float(x[k]) for x in rows]+[float(archived[k])]
            ceiling=max(all_values)
            a.set_xlim(-.03*ceiling,1.05*ceiling)
            a.xaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3))
            a.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            a.spines['left'].set_visible(False)
            if col==0:a.set_ylabel(t,weight='bold',labelpad=8)
            if row==0:a.set_title(title,fontsize=10.5,pad=9)
    legend=[Line2D([],[],marker='o',mfc='white',mec=INK,lw=0,label='First campaign'),
            Line2D([],[],marker='s',color=INK,lw=0,label='Additional gradient prior'),
            Line2D([],[],ls='--',color=MUTED,lw=1,label='V8 continuation')]
    fig.legend(handles=legend,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.55,.99),fontsize=9)
    fig.subplots_adjust(left=.136,right=.99,bottom=.052,wspace=.105,hspace=.17,top=.857)
    save(fig,'fresnel_scores')
def mechanics():
    raw=load('training');cal=load('control');fine=load('fine48')
    fig,axes=plt.subplots(2,3,figsize=(12.3,6.2))
    for i,t in enumerate(TARGETS):
        a,b,c=axes[i]
        for j,l in enumerate(('Change in gradient','Identical material replay','Grid sensitivity')):
            decorate(axes[i,j],l,'abcdef'[3*i+j])
        for arm in ('Port-Cayley','Port-CIE'):
            for phase in ('first','h1'):
                d=select(raw,target=t,phase=phase,n='24',event='direction',arm=arm)
                line(a,arm,[int(r['step']) for r in d],[float(r['angle_open']) for r in d],
                     ls='-' if phase=='first' else '--',marker=None,lw=1.6)
        a.set_xlim(0,29);a.set_xticks([1,7,14,21,28]);a.set_ylabel(t+'   /   angle (°)')
        if i:a.set_xlabel('Fine-grid LM step')
        ident=DATA[t][0]
        controls=select(cal,target=ident,trial='1')
        for k,r in enumerate(controls):
            x=float(r['FFT_s']);y=float(r['LU_s'])
            b.plot([k,k],[x,y],color=RULE,lw=2.3)
            b.scatter([k],[x],s=28,color=MUTED,zorder=4)
            b.scatter([k],[y],s=28,color='#007b77',marker='s',zorder=4)
            b.text(k,(x*y)**.5,f'{x/y:.1f}×',ha='center',va='center',
                   bbox=dict(fc='white',ec='none',pad=1),fontsize=8)
        b.set_yscale('log');b.set_ylabel('Audit time (s)');b.set_xlim(-.55,2.55)
        b.set_xticks(range(3),['4.00','6.00','7.25'])
        if i:b.set_xlabel('Frequency (GHz)')
        for k,arm in enumerate(('LM','Port-Cayley','Port-CIE')):
            for stage in ('first','h1'):
                r=unique(fine,target=t,arm=arm,phase=stage)
                line(c,arm,[0,1],[float(r['rel24']),float(r['rel48'])],
                     ls='-' if stage=='first' else '--',mfc='white' if stage=='h1' else COL[arm],
                     mec=COL[arm],mew=.8,ms=4)
        c.set_xticks([0,1],['24³','48³']);c.set_xlim(-.2,1.2)
        c.set_ylabel('Out-of-band TP error')
        c.yaxis.set_major_formatter(PercentFormatter(1,decimals=1));c.yaxis.set_major_locator(MaxNLocator(5))
        c.margins(y=.12)
        if i:c.set_xlabel('Readout grid')
    legend=handles(('LM','Port-Cayley','Port-CIE'))+[
        Line2D([],[],color=MUTED,ls='--',lw=1.3,label='Gradient prior'),
        Line2D([],[],marker='o',lw=0,color=MUTED,label='Full FFT'),
        Line2D([],[],marker='s',lw=0,color='#007b77',label='Support LU')]
    fig.legend(handles=legend,ncol=6,frameon=False,loc='upper center',bbox_to_anchor=(.51,1.008),fontsize=8.6)
    fig.subplots_adjust(left=.066,right=.985,top=.86,bottom=.106,hspace=.4,wspace=.35)
    save(fig,'fresnel_mechanism')

def mesh(x):
    # Exact exposed faces of the printed binary voxel support. Positive-axis view.
    cells=x>=.5
    colors=('#1b566a','#388399','#90bec5')
    faces=[];shade=[]
    for k in range(3):
        neighbor=np.roll(cells,-1,axis=k)
        move=[slice(None)]*3;move[k]=-1;neighbor[tuple(move)]=False
        ids=np.argwhere(cells & ~neighbor).astype(float)
        base=np.zeros((4,3))
        base[:,k]=1
        base[:,(k+1)%3]=[0,1,1,0]
        base[:,(k+2)%3]=[0,0,1,1]
        faces.append(ids[:,None,:]+base[None,:,:])
        shade.extend([colors[k]]*len(ids))
    xyz=np.concatenate(faces,axis=0)*(160/24)-80
    az,el=np.deg2rad([32,24])
    right=np.array([-np.sin(az),np.cos(az),0])
    front=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
    up=np.cross(front,right)
    order=np.argsort(xyz.mean(axis=1)@front,kind='stable')
    xy=xyz@np.stack([right,up],axis=1)
    return xy[order],np.asarray(shade)[order]
def volumes(t,phase):
    code,xyz=DATA[t]
    names=ARMS if phase=='first' else H1
    album=load('summary')
    with np.load(D/'materials.npz') as z:
        mats={'ref':z[code+'_ref'],**{a:z[f'{code}_{phase}_{a}'] for a in names}}
        refs=[z[code+f'_ref{k}'] for k in range(3)]
        lines=[z[code+f'_line{k}'] for k in range(3)]
        all_mesh={key:mesh(z[key]) for key in z if key.startswith(code+'_') and z[key].ndim==3}
    cloud=np.concatenate([q[0].reshape(-1,2) for q in all_mesh.values()])
    center=(cloud.max(axis=0)+cloud.min(axis=0))/2
    radius=max(np.ptp(cloud,axis=0))*.56
    num=len(mats)
    norm=PowerNorm(.5,1.,8.,clip=True)
    cmap=mpl.colormaps['viridis']
    fig=plt.figure(figsize=(8.8,1.69*num+1.18))
    gs=fig.add_gridspec(num,4,left=.186,right=.993,top=1-.63/fig.get_figheight(),
                        bottom=.78/fig.get_figheight(),hspace=.095,wspace=.085)
    for i,(name,chi) in enumerate(mats.items()):
        for q,d in enumerate(xyz):
            a=fig.add_subplot(gs[i,q])
            pix=int(np.floor((d+80)*24/160))
            layer=refs[q] if name=='ref' else np.take(chi,pix,axis=q)
            a.imshow(1+layer.T,origin='lower',extent=(-80,80,-80,80),cmap=cmap,norm=norm,
                     aspect='equal',interpolation='nearest')
            a.contour(lines[q].T,[.5],origin='lower',extent=(-80,80,-80,80),
                      linestyles='--',linewidths=.58,colors='white')
            a.set_xticks([-60,0,60],['−60','0','60'] if i==num-1 else [])
            a.set_yticks([-60,0,60],['−60','0','60'] if q==0 else [])
            if not i:a.set_title(f"{'xyz'[q]} = {d:g} mm",pad=5,fontsize=9.3)
            if i==num-1:
                a.set_xlabel(['y (mm)','x (mm)','x (mm)'][q],labelpad=1,fontsize=8)
                a.text(.055,.91,['z','z','y'][q],color='white',transform=a.transAxes,fontsize=7.6)
            a.tick_params(length=1.8,pad=2,labelsize=7.1)
            for s in a.spines.values():s.set_visible(False)
            if not q:
                info=LABEL[name]
                if i:
                    r=unique(album,phase=phase,arm=name,target=t)
                    info2=f"χ error {100*float(r['real_contrast_relative_l2']):.1f}%\nIoU {float(r['iou_in_box']):.3f}"
                else:info2='24³ cells\n160 mm box'
                a.text(-.23,.64,info,ha='right',va='center',transform=a.transAxes,fontsize=9.3,weight='normal')
                a.text(-.23,.39,info2,ha='right',va='center',transform=a.transAxes,fontsize=7.7,color=MUTED,linespacing=1.4)
        a=fig.add_subplot(gs[i,3])
        key=code+'_ref' if not i else f'{code}_{phase}_{name}'
        faces,colors=all_mesh[key]
        if len(faces):
            a.add_collection(PolyCollection(faces,facecolors=colors,edgecolors='#183f51',
                                           linewidths=.22,antialiaseds=True))
        else:a.text(*center,'Empty',ha='center',color=MUTED,fontsize=8)
        a.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius))
        a.set_aspect('equal');a.set_axis_off()
        if not i:
            a.set_title('Support   χ ≥ 0.5',pad=5,fontsize=9.3)
            r0=center[0]+.9*radius
            y0=center[1]-.95*radius
            a.plot([r0-20,r0],[y0,y0],color=INK,lw=1.2)
            a.text(r0-10,y0+.05*radius,'20 mm',fontsize=6.7,ha='center',color=INK)
    fig.text(.025,1-.23/fig.get_figheight(),t+('    /    H¹' if phase=='h1' else ''),ha='left',va='center',weight='bold',fontsize=11)
    cbax=fig.add_axes([.25,.257/fig.get_figheight(),.59,.092/fig.get_figheight()])
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cbax,orientation='horizontal',
                    ticks=[1,1.25,1.5,2,3,5,8])
    cb.set_label('Relative permittivity in slices',fontsize=8.4,labelpad=2)
    cb.ax.tick_params(labelsize=7.6,length=2)
    save(fig,t+'_'+phase)
def classic():
    events=load('training')
    fig,axes=plt.subplots(2,2,figsize=(9.6,5.9))
    for i,t in enumerate(TARGETS):
        a,b=axes[i]
        decorate(a,'Coefficient change','ac'[i]);decorate(b,'Candidate fit in original physics','bd'[i])
        for arm in ('FFT-CIE-I','FFT-air'):
            e=select(events,target=t,arm=arm,n='24',phase='first')
            aux=[q for q in e if q['event']=='auxiliary' and q['coefficient_rms']]
            line(a,arm,[float(q['wall']) for q in aux],[float(q['coefficient_rms']) for q in aux],ms=3.4)
            audits=[q for q in e if q['event']=='trial' and q['eligible']=='True']
            line(b,arm,[float(q['wall']) for q in audits],[float(q['fit']) for q in audits],kind='trial')
            ok=[q for q in e if q['accepted']=='True']
            line(b,arm,[float(q['wall']) for q in ok],[float(q['fit']) for q in ok],ms=4.6)
        a.axhline(.001,color=MUTED,lw=1,ls='--');a.set_yscale('log')
        a.set_ylabel(t+'   /   RMS change');b.set_ylabel('PP relative error');b.yaxis.set_major_formatter(PercentFormatter(1))
        for x in (a,b):
            x.set_xlim(-1,213);x.set_xticks([0,50,100,150,210])
            if i:x.set_xlabel('Fit wall time (s)')
    handles_legend=handles(('FFT-CIE-I','FFT-air'))+[
        Line2D([],[],marker='o',color=MUTED,mfc='white',ls=':',label='Audited proposal'),
        Line2D([],[],ls='--',color=MUTED,lw=1,label='Stage threshold')]
    fig.legend(handles=handles_legend,loc='upper center',bbox_to_anchor=(.51,.995),ncol=4,frameon=False)
    fig.subplots_adjust(left=.1,right=.98,top=.86,hspace=.4,wspace=.34,bottom=.11)
    save(fig,'fresnel_classic')
def spectrum():
    rows=load('spectrum')
    names=('Born','CIE','DR_support')
    theta=np.linspace(0,2*np.pi,361)
    fig,axes=plt.subplots(4,3,figsize=(8.35,10.7))
    z=np.load(D/'eigenvalues.npz')
    for i,r in enumerate(rows):
        for j,key in enumerate(names):
            a=axes[i,j]
            radius=1.09*max(1.,max(float(h[p+'_rho_'+key]) for h in rows for p in ('open','loaded')))
            a.set_aspect('equal');a.set_xlim(-radius,radius);a.set_ylim(-radius,radius)
            a.plot(np.cos(theta),np.sin(theta),ls='--',color='#70818c',lw=.7)
            a.axvline(0,color=RULE,lw=.45,zorder=-5);a.axhline(0,color=RULE,lw=.45,zorder=-5)
            for scope in ('open','loaded'):
                values=z['_'.join([r['target'],r['arm'],scope,key])]
                if scope=='open':
                    a.scatter(values.real,values.imag,facecolors='none',edgecolors='#637783',s=5,lw=.48,alpha=.76)
                else:
                    a.scatter(values.real,values.imag,facecolors=COL[r['arm']],s=2.3,lw=0,alpha=.57)
                imax=np.argmax(abs(values));v=values[imax]
                a.scatter([v.real],[v.imag],s=20,marker='s' if scope=='open' else 'o',
                           edgecolors=INK if scope=='open' else COL[r['arm']],lw=.8,facecolors='none',zorder=4)
            a.tick_params(labelsize=7,length=2,pad=2)
            a.xaxis.set_major_locator(MaxNLocator(5,steps=[1,2,5,10]))
            a.yaxis.set_major_locator(MaxNLocator(5,steps=[1,2,5,10]))
            desc=f"ρ  {float(r['open_rho_'+key]):.4f}  →  {float(r['loaded_rho_'+key]):.4f}"
            a.text(.5,1.018,desc,transform=a.transAxes,ha='center',va='bottom',color=INK,fontsize=8.4)
            if i==0:
                a.set_title(('Born','CIE, β = 0.6','Restricted DR, γ = 1')[j],pad=22,fontsize=10.4)
            if j==0:
                t=TARGETS[0 if r['target']=='target-01' else 1]
                a.text(-.23,.6,t,ha='right',va='center',transform=a.transAxes,fontsize=9.1,weight='normal')
                a.text(-.23,.49,r['arm'],ha='right',va='center',transform=a.transAxes,fontsize=8.5,color=COL[r['arm']])
                a.text(-.23,.38,r['dimension']+' DOFs',ha='right',va='center',transform=a.transAxes,fontsize=7.8,color=MUTED)
            if i==3:a.set_xlabel('Re λ',labelpad=2,fontsize=8)
    z.close()
    fig.text(.036,.94,'Im λ',fontsize=8.4,color=MUTED)
    legend=[Line2D([],[],color=MUTED,marker='o',mfc='white',ls='none',ms=4,label='Open'),
            Line2D([],[],color=COL['Port-Cayley'],marker='o',ls='none',ms=4,label='Port-Cayley state'),
            Line2D([],[],color=COL['Port-CIE'],marker='o',ls='none',ms=4,label='Port-CIE state'),
            Line2D([],[],color=MUTED,ls='--',lw=.8,label='Unit circle')]
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.57,.997),ncol=4,frameon=False,fontsize=8.4)
    fig.subplots_adjust(left=.184,right=.99,top=.926,bottom=.05,hspace=.30,wspace=.26)
    save(fig,'fresnel_spectra')
if __name__=='__main__':
    transfer();checkpoints();feedback();compare();mechanics();classic();spectrum()
    for t in TARGETS:
        for phase in ('first','h1'):volumes(t,phase)

