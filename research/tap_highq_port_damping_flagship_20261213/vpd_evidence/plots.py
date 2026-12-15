"""Paper A plates. No analyst-selected examples for the paired heatmaps."""
from pathlib import Path
import sys, csv, json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
Z=Path(__file__).resolve().parent
A=Z.parents[2]/'.artifacts'/Z.parent.name
D=A/Z.name
OUT=Z/'figures';OUT.mkdir(exist_ok=True)
E=Z/'tables';E.mkdir(exist_ok=True)
navy='#122E47';teal='#047B70';ochre='#C88723';red='#C1533B';blue='#3476B1';gray='#91A0AC';black='#213648'
col={'VPD':teal,'Frozen':ochre,'Adaptive':'#805296','Reverse':blue,'DBIM':red,'CIE':'#786964',
 'Multi':'#49688a','Probe':'#0A5363','Hop':gray,'SDBIM':'#8b7750','Small':'#8e5f96','Reset':'#c67987',
 'VPD_CIE':'#44867a','CIE_Reset':'#7998ad'}
plt.rcParams.update({'font.size':9.5,'axes.titlesize':11,'axes.titleweight':'bold','axes.spines.top':False,
 'axes.spines.right':False,'axes.labelcolor':black,'axes.edgecolor':'#9fb1bb','axes.linewidth':.7,
 'xtick.color':'#41566a','ytick.color':'#41566a','xtick.labelsize':8.5,'ytick.labelsize':8.5,
 'lines.linewidth':1.8,'text.color':navy,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
 'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
def rd(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def sel(rows,**kw):return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
def arr(rs,k):return np.array([float(r[k]) for r in rs])
def med(rs,k):return np.median(arr(rs,k))
def header(fig,title,sub):
    fig.text(.02,.973,title,va='top',weight='bold',size=16)
    fig.text(.02,.916,sub,va='top',size=10,color='#496275')
def save(fig,s):
    for ext in ['svg','pdf']:fig.savefig(OUT/(s+'.'+ext),bbox_inches='tight',pad_inches=.12)
    if '--preview' in sys.argv:fig.savefig(D/'.maxwell-scratch'/(s+'.png'),dpi=96,bbox_inches='tight')
    plt.close(fig)
def atlas():
    a=np.load(D/'balls'/'single.npz')
    fig,ax=plt.subplots(2,3,figsize=(11,7.45))
    fig.subplots_adjust(top=.813,left=.058,bottom=.092,right=.982,wspace=.23,hspace=.36)
    header(fig,'A single resonant tone  /  two unknown contrasts',
        'PEC cavity  ·  Q = 1000  ·  0.9975 f₁₁₀  ·  60 dB  ·  20³ data → 9³ fields  ·  289 equal-area starts')
    for j,(k,name) in enumerate([(0,'Physical LM'),(2,'VPD 12'),(4,'Frozen 12')]):
        b=ax[0,j];X=a['axis'];s=np.log10(a['surface'][k])
        lev=np.linspace(-6,1,29)
        im=b.contourf(X,X,s,levels=lev,extend='both',cmap='viridis_r')
        b.contour(X,X,s,levels=lev[::2],colors='w',linewidths=.4,alpha=.5)
        b.set_title(name,loc='left')
        b=ax[1,j]
        passed=a['passed'][k]
        b.pcolormesh(np.linspace(0,12,18),np.linspace(0,12,18),passed,cmap=ListedColormap(['#f2bba0','#81c5bb']),vmin=0,vmax=1,
                     edgecolor='white',linewidth=.34)
        b.set_title('%d / 289    after 24 steps'%passed.sum(),loc='left')
        for i,axis in enumerate(ax[:,j]):
            path=a['trajectory'][k,:,0,0]
            axis.plot(*path.T,color='white',lw=3.5)
            axis.plot(*path.T,color=navy,lw=1.3)
            axis.scatter(*path[0],s=25,edgecolors=navy,c='white',zorder=5)
            axis.scatter(*path[-1],s=24,c=navy,edgecolors='white',zorder=6)
            axis.scatter(*a['chi'],s=90,c='#ffb640',edgecolors=navy,lw=.65,marker='*',zorder=7)
            axis.set(xlim=(0,12),ylim=(0,12),xticks=[0,3,6,9,12],yticks=[0,3,6,9,12],aspect='equal')
            if i==1:axis.set_xlabel(r'Contrast $\chi_1$')
            if j==0:axis.set_ylabel(r'Contrast $\chi_2$')
    bar=fig.colorbar(im,ax=ax[0],pad=.018,fraction=.022,aspect=20,ticks=[-6,-4,-2,0])
    bar.set_label('log₁₀ normalized misfit')
    # Align the bottom row with the contour axes.
    for j in range(3):
        p=ax[0,j].get_position();q=ax[1,j].get_position()
        ax[1,j].set_position([p.x0,q.y0,p.width,q.height])
    fig.text(.022,.005,'Teal = pass    /    peach = miss     •     Star = truth    /    open circle = start    /    solid circle = final point.    Frozen contours use the plotted start.',fontsize=9)
    save(fig,'basin')

def mechanism():
    d=rd(E/'primary_direction.csv')
    fig,ax=plt.subplots(1,3,figsize=(12,4.95))
    fig.subplots_adjust(top=.73,left=.057,right=.98,bottom=.19,wspace=.35)
    header(fig,'The derivative separates two identical initial residuals',
            '12 full-wave objects  ·  Q = 300  ·  60 dB  ·  warm grey bands indicate a negative material-gradient cosine')
    x=np.arange(5);keys=[('VPD',0.),('Frozen',1.5),('VPD',1.5),('Frozen',12.),('VPD',12.)]
    labels=['LM','Fix\n1.5','VPD\n1.5','Fix\n12','VPD\n12']
    for a,j,title in zip(ax[:2],[1,-1],['A   Single tone  1.022 f₁₁₀','B   All six tones']):
        a.set_title(title,loc='left',pad=12)
        a.axhspan(-1,0,color='#f5eee8')
        a.axhline(0,color=gray,lw=.9)
        data=np.array([arr(sorted(sel(d,tone=j,method=m,delta=h),key=lambda r:int(r['obj'])),'cosine') for m,h in keys])
        a.plot(x,data,color=gray,alpha=.38,lw=.8)
        for k,((m,h),v) in enumerate(zip(keys,data)):
            a.scatter(np.full(12,k)+np.linspace(-.067,.067,12),v,c=col[m] if h else navy,alpha=.66,s=16,edgecolors='none',zorder=4)
            a.plot(k+np.array([-.2,.2]),[np.median(v)]*2,color=black,lw=2,zorder=5)
        a.set_xticks(x,labels);a.set_ylim(-.85,.85);a.set_yticks([-.8,-.4,0,.4,.8]);a.set_xlim(-.4,4.4)
        a.grid(axis='y',color=gray,lw=.4,alpha=.4)
    ax[0].set_ylabel('Cosine with the true contrast change')
    a=ax[2];a.set_title('C   One sign for a class of media',loc='left',pad=12)
    for j,(method,h,k) in enumerate([('VPD',0.,'minus_mean'),('Frozen',1.5,'minus_mean'),('VPD',1.5,'plus_mean'),('VPD',12.,'plus_mean')]):
        r=sel(d,tone=1,method=method,delta=h)
        v=np.sort(arr(r,k));clr=teal if k=='plus_mean' else red
        a.plot([v.min(),v.max()],[j,j],lw=2,color=clr)
        a.scatter(v,j+np.linspace(-.09,.09,len(v)),s=20,c=clr,alpha=.72)
        a.text(1.02,j,('+' if k=='plus_mean' else '−'),weight='bold',color=clr,va='center')
    a.set_yticks(np.arange(4),['LM','Fix 1.5','VPD 1.5','VPD 12']);a.set_ylim(3.5,-.5)
    a.axvline(.5,color=gray,ls='--',lw=1)
    a.set_xlim(-.02,1.1);a.set_xticks([0,.25,.5,.75,1])
    a.set_xlabel('Required lower bound on mean contrast')
    fig.text(.058,.028,'A–B   Each line tracks one object. Bars show medians.      C   Noise-aware sufficient condition at 1.022 f₁₁₀.   + toward truth     − away from truth',fontsize=9)
    save(fig,'weights')

def phase():
    q0=rd(E/'phase_q.csv')
    cells=rd(E/'phase_cells.csv')
    z0=[('VPD','VPD'),('Reverse','Reverse hop'),('Adaptive','Adaptive hop'),('Frozen','Frozen 12'),('Probe','Data-selected Δ'),('CIE','CIE-I'),('DBIM','DBIM')]
    qs=[30,100,300,1000]
    fig,ax=plt.subplots(1,2,figsize=(12,5.45),gridspec_kw={'width_ratios':[1,1.5]})
    fig.subplots_adjust(top=.73,left=.063,bottom=.16,right=.965,wspace=.29)
    header(fig,'Changing frequency order helps, but the gap widens at high Q',
          '4 shapes × 4 contrasts × 5 noise levels for each Q. Each tile at right is the paired difference in passes out of 4 shapes.')
    a=ax[0];a.set_title('A   Joint passes per 80 conditions',loc='left',pad=13)
    for m,name in z0:
        v=[int(sel(q0,method=m,q=q)[0]['joint']) for q in qs]
        a.plot(range(4),v,color=col[m],label=name,ls='--' if m in ['Probe','Adaptive','CIE'] else '-',
               marker='o' if m not in ['Probe','Adaptive'] else 'x',markersize=5,lw=1.9)
    a.set_xticks(range(4),qs);a.set_xlabel('Empty cavity Q');a.set_ylim(-3,84);a.grid(axis='y',color='#dde7e9');a.set_axisbelow(True)
    a.legend(loc='upper center',ncol=3,fontsize=8.2,bbox_to_anchor=(.5,-.17),columnspacing=1.1,handlelength=1.7)
    a=ax[1];a.set_title('B   VPD minus reverse hopping',loc='left',pad=13)
    vals=[]
    for q in qs:
        line=[]
        for eps in [4,6,9,12]:
            for snr in [40,50,60,70,'inf']:
                cell=sel(cells,q=q,eps=eps,snr=snr)
                x,y=[int(sel(cell,method=m)[0]['joint']) for m in ('VPD','Reverse')]
                line.append(x-y)
        vals.append(line)
    v=np.array(vals)
    cmap=LinearSegmentedColormap.from_list('p',['#b44027','#f0c2a1','#f4f7f6','#6cb9b2','#065b5e'])
    a.pcolormesh(v,cmap=cmap,vmin=-4,vmax=4,edgecolors='white',linewidth=.6)
    a.invert_yaxis();a.set_yticks(.5+np.arange(4),qs);a.set_ylabel('Q')
    a.set_xticks(np.arange(20)+.5,['40','50','60','70','∞']*4,fontsize=7.3)
    for j,e in enumerate([4,6,9,12]):
        a.text(j*5+2.5,4.64,'εᵣ = '+str(e),ha='center',va='top',fontsize=9.5,color=navy)
        if j:a.axvline(5*j,color=navy,lw=.9)
    for (j,k),d in np.ndenumerate(v):
        a.text(k+.5,j+.5,('%+d'%d if d else '0'),ha='center',va='center',fontsize=8,
            color='white' if abs(d)>2 else (black if d else gray),weight='bold' if d else 'normal')
    fig.text(.525,.0,'Within each contrast block, SNR increases from 40 dB to noiseless.',fontsize=8.6)
    save(fig,'phase')

def speed():
    data=rd(E/'primary_prefix.csv');overall=rd(E/'primary_summary.csv')
    fig,ax=plt.subplots(1,3,figsize=(12,4.8));fig.subplots_adjust(top=.72,left=.06,right=.984,wspace=.24,bottom=.2)
    header(fig,'How quickly do the physical predictions improve?',
        'Same L4  ·  12 primary targets  ·  synchronized wall clock for four targets per batch  ·  material and wave curves use medians')
    methods=['VPD','SDBIM','Reverse','Frozen','CIE','DBIM']
    for j,(a,key,ttl,gate) in enumerate(zip(ax,['fine_rel','H2','joint'],['A   Contrast error','B   Held-out H2 error','C   Joint passes out of 12'],[.5,.3,None])):
        a.set_title(ttl,loc='left',pad=10)
        for mi,m in enumerate(methods):
            pts=[float(sel(data,view='t'+str(w),method=m)[0][key]) for w in (3,8,20)]+[float(sel(overall,method=m)[0][key])]
            a.plot(range(4),pts,marker='o',c=col[m],label={'SDBIM':'S-DBIM–LM','CIE':'CIE-I'}.get(m,m),ms=4.6,lw=1.7,ls='--' if mi in (1,3,5) else '-',zorder=7-mi)
        if gate:a.axhline(gate,ls=':',color=gray,lw=1.15)
        a.grid(axis='y',lw=.6,color='#d9e2e5');a.set_axisbelow(True)
        if j==1:a.set_yscale('log')
        if j==2:a.set_ylim(-.24,6.5)
        a.set_xticks(range(4),[3,8,20,45]);a.set_xlabel('Budget (s)')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=6,fontsize=9)
    save(fig,'speed')


def draw_slice(a,x,vmax=11,axis=2,index=None):
    if index is None:index=len(x)//2
    u=np.take(x,index,axis=axis).T
    cmap=LinearSegmentedColormap.from_list('ink',['#f7f8f5','#b2dbcf','#409698','#275880','#491e70','#b9414e','#ed9c30'])
    im=a.pcolormesh(u,cmap=cmap,vmin=0,vmax=vmax,edgecolor='none',linewidth=0)
    a.set_xticks([]);a.set_yticks([]);a.set_aspect('equal')
    for edge in a.spines.values():edge.set_visible(True);edge.set_linewidth(.52)
    return im
def mesh():
    src=D/'std'
    rows=rd(E/'resolution.csv')
    fig,ax=plt.subplots(4,5,figsize=(11.2,9.45))
    fig.subplots_adjust(top=.85,left=.102,right=.94,bottom=.066,wspace=.26,hspace=.39)
    header(fig,'Finer voxels lower the representation floor, yet a void can be missed',
           'Central xy planes  ·  actual voxel values  ·  common contrast scale  ·  labels below each image show relative error')
    headings=['Truth 20³','Best L² on 16³','Inversion 8³','Refined 12³','Refined 16³']
    for a,title in zip(ax[0],headings):a.set_title(title,pad=11,fontsize=10.4)
    sys.path.insert(0,str(Z.parent))
    from objects3 import project
    for j,(key,m) in enumerate([('s03','DBIM'),('s03','VPD'),('s05','DBIM'),('s05','VPD')]):
        y=np.load(src/'truth'/(key+'.npz'))['x']
        images=[y,project(y,16)]
        rr=sel(rows,key=key,method=m)
        names=['two spheres' if key=='s03' else 'layered shell','floor %.3f'%float(sel(rr,n=16)[0]['floor'])]
        for n in [8,12,16]:
            images.append(np.load(src/'audit'/(key+'_n%d_'%n+m+'.npz'))['x'])
            names.append('%.3f'%float(sel(rr,n=n)[0]['fine_rel']))
        ax[j,0].set_ylabel(m+'\n'+('3.75 mm gap' if key=='s03' else 'central void'),fontsize=10,labelpad=8)
        for a,x,title in zip(ax[j],images,names):
            im=draw_slice(a,x,12)
            a.set_xlabel(title,fontsize=9,labelpad=4.5)
    fig.colorbar(im,cax=fig.add_axes([.95,.22,.012,.48]),label='Real contrast',ticks=[0,3,6,9,12])
    fig.text(.095,.008,'The two refinements start from the same 8³ estimate in each row. The 16³ shell in the VPD row retained the transferred start.',size=9)
    save(fig,'mesh')
def standard():
    src=D/'std'
    rows=rd(E/'resolution.csv')
    fig,ax=plt.subplots(4,8,figsize=(13,7.8))
    fig.subplots_adjust(top=.80,left=.059,right=.948,bottom=.08,wspace=.15,hspace=.35)
    header(fig,'Standard shapes  /  the 8³ contrast gate is below every projection floor',
        '20³ reference vs. 8³ estimates  ·  center xy planes  ·  shared scale  ·  columns 6 and 7 have the same real contrast but different loss')
    for i,name in enumerate(['Austria 3D','Gap 7.5','Gap 3.75','Gap 1.875','Shell','Mixed','Loss mismatch','Perforated']):
        k='s%02d'%(i+1)
        y=np.load(src/'truth'/(k+'.npz'))['x']
        ax[0,i].set_title(name,fontsize=9.5,pad=8)
        for j,m in enumerate(['Truth','DBIM','Reverse','VPD']):
            row=sel(rows,n=8,key=k,method='VPD' if j==0 else m)[0]
            x=y if not j else np.load(src/'audit'/(k+'_n8_'+m+'.npz'))['x']
            im=draw_slice(ax[j,i],x,12)
            label='floor %.3f'%float(row['floor']) if not j else '%.3f'%float(row['fine_rel'])
            ax[j,i].set_xlabel(label,fontsize=8.5,labelpad=5)
            if not i:ax[j,i].set_ylabel(m,labelpad=7)
    fig.colorbar(im,cax=fig.add_axes([.958,.2,.011,.5]),label='Real contrast',ticks=[0,3,6,9,12])
    fig.text(.06,.008,'Gaps are in mm. Values below reconstructions are 3D contrast errors on the original volumes, without interpolation.',size=9.5)
    save(fig,'standard')
def crossover():
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.8));fig.subplots_adjust(top=.71,wspace=.34,bottom=.23,left=.07,right=.97)
    header(fig,'Separating direction, wave agreement and recovered parameters',
           'Independent Yee solver  ·  three mesh densities  ·  one two-sphere geometry, with known support')
    r=rd(E/'yee.csv');v=rd(E/'transfer.csv')
    a=ax[0];a.set_title('A   Two near-resonant tones',loc='left',pad=10)
    for m,key,clr in [('LM','d0.0',navy),('Frozen 1.5','f1.5',ochre),('VPD 1.5','d1.5',teal),('Frozen 12','f12.0','#a14f66'),('VPD 12','d12.0',blue)]:
        for j in [0,1]:
            y=arr(sel(r,j=j),key)
            a.plot([40,60,80],y,color=clr,lw=1.6,marker='o' if j==0 else 'x',markersize=4,
                  ls='-' if j==0 else '--',label=m if j==0 else None)
    a.set(ylim=(-1.08,1.08),xticks=[40,60,80],xlabel='Yee cells along x',ylabel='Initial gradient cosine')
    a.axhline(0,color=gray,lw=.8);a.grid(axis='y',color='#dedede',lw=.4)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3,fontsize=8.5,columnspacing=.9)
    a=ax[1];a.set_title('B   Transfer to 9³ inversion',loc='left',pad=10)
    for k,(mode,name,clr) in enumerate([('raw','Uncorrected',blue),('blank','Blank corrected',teal)]):
        methods=['LM','Fixed1.5','VPD1.5','Fixed12','VPD12']
        values=[arr(sel(v,mode=mode,method=m),'passed').sum() for m in methods]
        bars=a.bar(np.arange(5)+(k-.5)*.35,values,width=.34,label=name,color=clr)
        a.bar_label(bars,fmt='%.0f',fontsize=8.5,padding=2)
    a.set_xticks(np.arange(5),['LM','Fix 1.5','VPD 1.5','Fix 12','VPD 12'])
    a.set_ylabel('Passes out of 9 grid / band conditions');a.set_ylim(0,9)
    a.set_yticks([0,3,6,9]);a.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,fontsize=9)
    fig.text(.067,-.013,'Solid = 0.9975 f₁₁₀. Dashed = 0.999 f₁₁₀. Each transfer starts from (0.025, 0.025). The 9 cases reuse one physical object.',fontsize=9.1)
    save(fig,'yee')


def bandtest():
    data=rd(E/'bands.csv')
    order=['DBIM','Hop','Reverse','Adaptive','Frozen','Multi','VPD','Probe']
    labels=['DBIM','Ascending','Descending','Adaptive','Frozen 12','Three starts','VPD 12','Probe']
    fig,ax=plt.subplots(2,3,figsize=(11.85,7.6),gridspec_kw={'height_ratios':[1.1,1]})
    fig.subplots_adjust(top=.816,left=.105,right=.978,bottom=.099,wspace=.19,hspace=.25)
    header(fig,'What changes when the allowed band moves?',
      'Same eight specimens  ·  16³ data → 8³ free voxels  ·  Q = 300  ·  60 dB  ·  a filled cell passes all four tests')
    for band,name in enumerate(['I    Above the first pole','II   Near the first pole','III  Mixed'],1):
        a=ax[0,band-1];b=ax[1,band-1]
        p=sel(data,band=band)
        def values(m,k):return arr(sorted(sel(p,method=m),key=lambda r:int(r['obj'])),k)
        y=np.stack([values(m,'passed') for m in order])
        a.pcolormesh(y,cmap=ListedColormap(['#eff1f3',teal]),vmin=0,vmax=1,edgecolor='white',linewidth=.9)
        for j,tot in enumerate(y.sum(1)):
            a.text(8.25,j+.5,'%d'%tot,weight='bold',ha='left',va='center')
        a.set(xlim=(0,8.95),ylim=(8,0),xticks=np.arange(8)+.5,xticklabels=np.arange(1,9),
              yticks=np.arange(8)+.5,yticklabels=labels if band==1 else ['']*8)
        a.set_title(name,loc='left',pad=10);a.tick_params(length=0)
        a.axvline(4,color=navy,lw=1)
        for s in a.spines.values():s.set_visible(False)
        for m in ('Reverse','Frozen','DBIM','VPD'):
            b.plot(range(1,9),values(m,'fine_rel'),marker='o',markersize=4.1,label=m,color=col[m],lw=1.9 if m=='VPD' else 1.2)
        b.axhline(.50,ls='--',lw=.8,c=navy);b.set_xticks(range(1,9))
        lim=max(.9,arr([r for r in data if r['method'] in ('Reverse','Frozen','DBIM','VPD')],'fine_rel').max()*1.035)
        b.set(ylim=(0,lim),xlabel='Specimen')
        if band==1:b.set_ylabel('Material error')
        b.grid(alpha=.19);b.set_axisbelow(True)
    fig.legend(*ax[1,0].get_legend_handles_labels(),ncol=4,loc='upper right',bbox_to_anchor=(.983,.89))
    save(fig,'bands')
def sections():
    rows=rd(E/'bands.csv')
    for case in (3,7):
        band=2
        b=2*(band-1)+(case-1)//4;index=(case-1)%4
        truth=np.load(D/'truth_bands'/('g%d.npz'%case))['x'].reshape(16,16,16)
        fig,ax=plt.subplots(3,5,figsize=(11.7,7.8))
        fig.subplots_adjust(left=.062,right=.918,top=.802,bottom=.079,hspace=.087,wspace=.095)
        header(fig,'Restricted band   /   eccentric core, specimen %02d'%case,
             'Orthogonal sections through the positive central cell  ·  common scale  ·  volume fraction at contrast ≥ 0.30')
        for i,m in enumerate(['Truth','DBIM','Reverse','Frozen','VPD']):
            if not i:x=truth
            else:x=np.load(D/'fit_bands'/('b%02d_%s.npz'%(b,m)))['x'][index].reshape(8,8,8)
            for j,plane in enumerate(('yz','xz','xy')):
                a=ax[j,i];im=draw_slice(a,x,vmax=12,axis=j)
                if i==0:a.set_ylabel(plane,rotation=0,labelpad=19,weight='bold')
            ax[0,i].set_title(['Truth   16³','DBIM','Descending','Frozen 12','VPD 12'][i],pad=11)
            err=('   E %.3f'%float(sel(rows,obj=case,band=band,method=m)[0]['fine_rel'])) if i else ''
            ax[2,i].set_xlabel('Vol %.1f%%'%((x>=.3).mean()*100)+err)
        fig.colorbar(im,cax=fig.add_axes([.936,.165,.012,.57]),label='Real contrast',ticks=[0,3,6,9,12])
        save(fig,'sections%02d'%case)
def restricted():
    fig,ax=plt.subplots(1,2,figsize=(12.2,6.9),gridspec_kw={'width_ratios':[1,1.25]})
    fig.subplots_adjust(top=.78,left=.076,right=.98,bottom=.121,wspace=.4)
    header(fig,'Band II   /   initial direction and final material error',
       'Eight paired specimens  ·  every starting frequency, then nearest first  ·  post-hoc orders and current controls')
    d=sel(rd(E/'bands_direction.csv'),band=2)
    a=ax[0]
    a.set_title('A    At the uniform initial material',loc='left')
    a.axhline(0,c=navy,lw=.8)
    colors=[red,ochre,teal];names=['Physical','Frozen 12','VPD 12']
    for k,(m,u) in enumerate([('VPD','0.0'),('Frozen','12.0'),('VPD','12.0')]):
        q=sel(d,method=m,delta=u)
        positions=np.arange(7)+.22*(k-1)
        values=[arr(sel(q,tone=j),'cosine') for j in [0,1,2,3,4,5,-1]]
        a.vlines(positions,[v.min() for v in values],[v.max() for v in values],colors[k],lw=2)
        a.scatter(positions,[np.median(v) for v in values],s=42,c=colors[k],label=names[k],zorder=4)
    a.set(xticks=range(7),xticklabels=['.997','1.002','1.007','1.012','1.017','1.022','All'],
          ylim=(-1,1),xlabel='Frequency ratio',ylabel='Cosine with true material increment')
    a.axvspan(5.5,6.48,color='#ebf0f2',zorder=-1)
    a.set_xlim(-.5,6.5)
    for i in [0,3,4,5]:a.plot(i,-.90,marker='s',color=navy,ms=5)
    a.legend(loc='upper center',ncol=3,fontsize=8.2,columnspacing=1.1,handlelength=.7)
    a.tick_params(axis='x',labelsize=8)
    d=rd(E/'start_pool.csv')
    q=sel(rd(E/'bands.csv'),band=2)+sel(rd(E/'extra.csv'),selection='currents')
    b=ax[1]
    b.set_title('B    Independent physical replay',loc='left')
    b.axvspan(0,.50,facecolor='#e2f2ec')
    b.axvline(.5,c=teal,ls='--',lw=.95)
    arms=['Adaptive','Frozen','SDBIM','CIE','VPD']
    labs=['Start '+str(i) for i in range(1,7)]+['Adaptive','Frozen 12','S-DBIM','CIE-I','VPD 12']
    for k in range(11):
        group=sel(d,start=k+1) if k<6 else sel(q,method=arms[k-6])
        color=blue if k<6 else col[arms[k-6]]
        v=arr(sorted(group,key=lambda r:int(r['obj'])),'fine_rel')
        b.hlines(k,v.min(),v.max(),colors=color,lw=.9,alpha=.45)
        b.scatter(v,k+np.linspace(-.17,.17,len(v)),c=color,s=16,alpha=.75,zorder=4,edgecolor='white',lw=.3)
        b.plot(np.median(v),k,marker='|',color=navy,ms=15,markeredgewidth=1.8,zorder=5)
    b.set(yticks=range(11),yticklabels=labs,xlim=(0,1.08*max(arr(d,'fine_rel').max(),arr(sel(q,method='CIE'),'fine_rel').max(),
        arr(sel(q,method='SDBIM'),'fine_rel').max(),arr(sel(q,method='Adaptive'),'fine_rel').max(),arr(sel(q,method='Frozen'),'fine_rel').max())),ylim=(10.65,-.68),xlabel='Material error')
    b.axhline(5.5,color='#afbdc7',lw=.7)
    b.grid(axis='x',color='#b4c1cf',alpha=.38);b.set_axisbelow(True)
    fig.text(.02,.01,'A    Median and range. Squares flag the four-tone subset.          B    Dots show individual fits. Bars show medians. Shading marks error < 0.50.',size=9.4)
    save(fig,'restricted')
if __name__=='__main__':
    for render in [atlas,mechanism,phase,speed,mesh,standard,crossover,bandtest,sections,restricted]:
        render()
