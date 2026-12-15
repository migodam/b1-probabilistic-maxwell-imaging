"""Vector-only figures. English labels. All voxels are native piecewise constants."""
from pathlib import Path
import sys,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap,to_rgb
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
import numpy as np
from cases import *
from diagnostics import rows,bykey
OUT=D/'figures'; OUT.mkdir(exist_ok=True)
N,T,V,O='#163F6B','#0D7A67','#C44536','#C98A2C'
light='#E9EFF4';gray='#52687D'
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.titleweight':'bold','axes.titlecolor':N,
  'font.family':'DejaVu Sans','text.color':N,'xtick.color':gray,'ytick.color':gray,'axes.labelcolor':N,'axes.edgecolor':N,
  'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'xtick.major.size':2.1,'ytick.major.size':2.1,
  'legend.frameon':False,'legend.fontsize':7.2,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
LABEL=dict(DBIM='DBIM-LM',Reverse='Rev-Hop',Frozen='Fixed-12',SDBIM='S-DBIM-LM',VPD='VPD-12',Probe='Data-Driven VPD')
HARD=['ideal','phase1','phase2','phase5','edge02','edge05','surf300','cu','strip','combo']
HD=['Nominal','Phase 1°','Phase 2°','Phase 5°','Size 0.2 mm','Size 0.5 mm','Wall Q ≈ 300','Copper','Strip','Combined']
family={'elbow':'3-D elbow','pockets':'Twin void','eccentric':'Offset core and shell','crossed':'Crossed tunnels'}
cmap=LinearSegmentedColormap.from_list('contrast',['#FFFFFF','#D9E6F0',N,T,O,V],N=256)
def title(fig,name,sub):
    fig.text(.055,.952,name,va='top',size=13,weight='bold')
    fig.text(.055,.895,sub,va='top',size=8,color=gray)
def save(fig,name):
    for ext in ['pdf','svg']:fig.savefig(OUT/(name+'.'+ext),facecolor='white')
    plt.close(fig)
def finish(ax):
    ax.grid(axis='y',color=light,lw=.7);ax.set_axisbelow(True)
def med(a,k,**q):return float(np.median([float(r[k]) for r in a if all(r[v]==str(u) for v,u in q.items())]))
def bars3d(ax,x):
    mask=x>=.3;n=len(x)
    axes=np.array([[.86,-.42],[-.76,-.50],[0.,1.02]])
    poly=[];colors=[];depth=[]
    for d in range(3):
        other=[i for i in range(3) if i!=d]
        nxt=np.roll(mask,-1,axis=d);nxt.swapaxes(0,d)[-1]=False
        coords=np.argwhere(mask & ~nxt)
        if not len(coords):continue
        base=coords+np.eye(3)[d]
        a,b=np.eye(3)[other]
        quad=base[:,None,:]+np.array([a*0,a,a+b,b])[None,:,:]
        poly.extend((quad/n-.5)@axes)
        depth.extend(quad.mean(1)@np.cross(axes[:,1],axes[:,0]))
        color=np.clip(np.array(to_rgb(T))[None,:]*(.91+.16*coords[:,2,None]/n)+np.array([.09,.15,.18]),0,1)
        colors.extend(color*[.86,.64,1.10][d])
    if poly:
        ix=np.argsort(depth)
        ax.add_collection(PolyCollection(np.array(poly)[ix],facecolors=np.array(colors)[ix],linewidths=.30,
                          edgecolors=np.array(colors)[ix],antialiased=True))
    else:ax.text(.5,.5,'Empty',ha='center',va='center',transform=ax.transAxes,color=gray)
    for k in range(3):
        for a,b in [(0,0),(0,1),(1,0),(1,1)]:
            v=np.array([[a,b,0.],[a,b,1.]])[:,np.roll([2,0,1],k)]
            p=(v-.5)@axes
            ax.plot(*p.T,color=gray,alpha=.35,lw=.3,zorder=0)
    ax.set(xlim=(-1.03,1.03),ylim=(-1.03,1.03));ax.set_aspect('equal');ax.axis('off')
def plane(ax,x,d):
    j=[2,1,0][d]
    z=np.take(x,len(x)//2,axis=j).T
    ax.pcolormesh(z,vmin=0,vmax=12,cmap=cmap,edgecolors='face',linewidth=.22,antialiased=False)
    ax.set_xticks([]);ax.set_yticks([]);ax.set_aspect('equal')
    for s in ax.spines.values():s.set(visible=True,color='#8098AC',linewidth=.37)
def atlas(g,tags,inputs=None):
    a=rows(g+'_results');xs=np.load(FOLD/(g+'_images.npz'))['x']
    selected={bykey(r):(r,x) for r,x in zip(a,xs)}
    for tag in tags:
        arm=arms(tag);n=len(arm)+1
        for c in inputs or modes(tag):
            name='atlas_'+tag+'_'+c
            with PdfPages(OUT/(name+'.pdf'),metadata={'Title':'Native contrast and three-dimensional support'}) as pdf:
                for b in ['II','III']:
                    for i in range(1,7):
                        obj=iid(tag,i)
                        X=np.load(FOLD/'offline'/(obj+'.npz'))['x']
                        A=[selected[tag,b,c,m,obj] for m in arm]
                        sels=[(None,X)]+A
                        fig=plt.figure(figsize=(11.,8.2))
                        z=A[0][0]
                        lab={'raw':'Uncorrected','cal':'Empty-cavity correction','base':'Nominal model'}[c]
                        instrument={'long':'Extended cavity','yee':'Yee 80','yie':'Integral model','y60':'Yee 60','twin':'Original cavity'}.get(tag,HD[HARD.index(tag)] if tag in HARD else tag)
                        fig.text(.051,.95,f"{obj}   /   {family[z['family']]}     ·     Band {b}     ·     {instrument}",size=15,weight='bold')
                        fig.text(.051,.908,f"{lab}     |     Peak relative permittivity {z['epsilon']}     |     30 mm field of view",size=9,color=gray)
                        df=(.918/n)
                        for j,(r,x) in enumerate(sels):
                            l=.055+j*df
                            color=N if r is None else T if int(r['joint']) else V
                            fig.text(l+df*.5,.851,('Reference' if j==0 else LABEL[arm[j-1]]),ha='center',size=8.9,weight='bold',color=color)
                            for s in range(4):
                                h=.176;bottom=.653-.186*s
                                ax=fig.add_axes([l+.002,bottom,df-.004,h])
                                if s<3:plane(ax,x,s)
                                else:bars3d(ax,x)
                                if j==0:fig.text(.031,bottom+h/2,['XY','XZ','YZ','3-D'][s],ha='center',va='center',size=9,rotation=90,weight='bold')
                            if j:
                                fig.text(l+df*.5,.067,'%.3f  /  %.3f'%(float(r['fine_rel']),float(r['fine_iou'])),color=color,ha='center',size=9.2,weight='bold')
                                fig.text(l+df*.5,.042,'%.3f  /  %.3f'%(float(r['H1']),float(r['H2'])),color=gray,ha='center',size=8.6)
                            else:
                                fig.text(l+df*.5,.067,'Rel. L2  /  IoU',ha='center',size=9,weight='bold')
                                fig.text(l+df*.5,.042,'H1  /  H2',ha='center',size=8.6,color=gray)
                        cb=fig.add_axes([.69,.927,.265,.018])
                        vals=np.linspace(0,12,128)[None,:]
                        cb.pcolormesh(np.linspace(0,12,129),[0,1],vals,cmap=cmap,vmin=0,vmax=12,edgecolors="face",linewidth=.22,antialiased=False)
                        cb.set_xticks([0,3,6,9,12]);cb.set_yticks([]);cb.tick_params(labelsize=7)
                        fig.text(.051,.012,'Central planes at 0+ mm    •    Solid support at contrast ≥ 0.30    •    Teal labels meet all four criteria    •    Vermilion labels mark misses',size=7.4,color=gray)
                        pdf.savefig(fig)
                        if i==1 and b=='II' and tag in ('yee','long','strip','ideal') and c!='raw':
                            fig.savefig(OUT/(name+'_sample.svg'))
                        plt.close(fig)
            print('atlas',name,flush=True)
def formal():
    z=rows('math_vpd');x=[.25,.5,1,1.5,3,6,12]
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.48),gridspec_kw={'width_ratios':[1.08,1]})
    fig.subplots_adjust(left=.077,right=.964,bottom=.168,top=.692,wspace=.59)
    title(fig,'Equation checks','Relative defects in double precision     /     no image scores')
    a,r=axes
    for col,lab,color,mark in [('identity','Two-sided identity',N,'o'),('roundtrip','Inverse map',T,'s'),('derivative','Finite difference',O,'^')]:
        v=[max(float(u[col]) for u in z if float(u['delta'])==d) for d in x]
        a.semilogy(np.arange(7),v,marker=mark,color=color,lw=1.5,ms=4,label=lab)
    a.set_xticks(range(7),['.25','.5','1','1.5','3','6','12']);a.set_xlabel('Damping increment')
    a.set_title('(a)   Port transform',loc='left',pad=7)
    a.set_ylim(1e-17,2e-6);a.legend(loc='upper left',ncol=1,fontsize=6.7,handlelength=1.4)
    a.set_yticks(10.**np.arange(-16,-6,2));finish(a)
    checks=[('Yee transform','yee_equations','max_transform_difference'),('Yee curl','yee_stencil_verification','curl_residual'),
        ('Wall trace','wall_identity','trace_identity'),('Wall quadrature','wall_identity','K_quadrature'),
        ('Gap reaction','strip_subdivision','relative'),('Mutual reaction','strip_subdivision','mutual_relative')]
    for i,(lab,tab,k) in enumerate(checks):
        y=max(float(v[k]) for v in rows(tab))
        color=[N,N,T,T,O,O][i]
        r.hlines(i,1e-16,y,color=color,lw=1.5)
        r.plot(y,i,'o',color=color,ms=4)
        r.text(y*1.44,i,'%.1e'%y,va='center',size=7)
    r.set_yticks(range(6),[q[0] for q in checks]);r.set_xscale('log');r.set_xlim(1e-16,6e-12)
    r.set_ylim(5.6,-.6);r.set_title('(b)   Independent evaluations',loc='left',pad=7)
    r.set_xlabel('Maximum relative difference');r.spines['left'].set_visible(False)
    save(fig,'01_equations')
def resolution():
    fig,ax=plt.subplots(1,2,figsize=(8.4,3.84))
    fig.subplots_adjust(top=.726,bottom=.155,left=.091,right=.966,wspace=.36)
    title(fig,'Grid sensitivity of Yee observations','Discretization limits     /     empty-subtracted signals     /     matched ports and two open receivers')
    a,b=ax
    dat=rows('yee_dev_convergence')+rows('yee_dev_finer_convergence')
    for k,lab,c,m in [('II','Band II',N,'o'),('III','Band III',T,'s'),('H2','H2',V,'^')]:
        y=[float(r['scatter_F16']) for r in dat if r['band']==k]
        a.semilogy(np.arange(4),y,color=c,marker=m,label=lab,lw=1.55,ms=4)
    a.legend(ncols=3,loc='lower left',handlelength=1.,columnspacing=.85)
    a.set_xticks(range(4),['40–60','60–80','80–100','100–120'])
    a.set_xlabel('Successive grid sizes along x');a.set_ylabel('Relative change')
    a.set_title('(a)   Separate two-inclusion volume',loc='left',pad=8)
    dat=rows('yee_mesh_limits')
    for j,(lab,k,p,c) in enumerate([('II','II','F16',N),('III','III','F16',T),('II','II','H1',N),('III','III','H1',T),('H2','H2','F16',V)]):
        vals=[float(r['relative_change']) for r in dat if r['ports']==p and r['band']==k]
        b.scatter(j+np.linspace(-.17,.17,len(vals)),vals,s=14,facecolor='white',edgecolor=c,lw=.9,zorder=5)
        v=np.median(vals);b.hlines(v,j-.29,j+.29,lw=1.8,color=c,zorder=6)
        b.text(j,.017,'%.3f'%v,ha='center',size=7.4,weight='bold',color=c)
    b.set_xticks(range(5),['II\n16 × 16','III\n16 × 16','II\nH1','III\nH1','H2\n16 × 16'])
    b.set_title('(b)   Six test objects, 60 to 80 cells',loc='left',pad=8)
    for t in ax:
        t.set_yscale('log');t.set_ylim(.0005,.61);t.axhline(.001,color=O,ls='--',lw=1.2)
        t.text(.98,.17,'60 dB noise',ha='right',va='top',transform=t.transAxes,color='#895E19',fontsize=7.2)
        finish(t)
    a.legend(ncols=3,loc='lower left',bbox_to_anchor=(0.,.25),handlelength=1.,columnspacing=.85)
    save(fig,'02_mesh_limits')
def mesh_shift():
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.65))
    fig.subplots_adjust(top=.72,bottom=.16,left=.085,right=.967,wspace=.26)
    title(fig,'Damping and grid mismatch','Relative transformed differences between 60 and 80 cells     /     no fitted materials')
    d=rows('yee_transformed_data')
    for a,b in zip(axes,['II','III']):
        xx=[0,.25,.5,1,1.5,3,6,12]
        y=np.array([[float(r['tone_weighted']) for r in d if r['band']==b and float(r['delta'])==h] for h in xx])
        a.plot(np.arange(8),y,c='#B6C7D8',lw=.88)
        a.plot(np.arange(8),np.median(y,axis=1),color=N if b=='II' else T,lw=2.,marker='o',ms=4)
        a.set_title('(%s)   Band %s'%('a' if b=='II' else 'b',b),loc='left',pad=8)
        a.set_xticks(range(8),['0','.25','.5','1','1.5','3','6','12']);a.set_xlabel('Damping increment')
        a.set_xlim(-.18,7.2);a.set_ylim(0,1.09*max(float(v["tone_weighted"]) for v in d));finish(a)
        a.text(.97,.92,'Six objects and median',ha='right',transform=a.transAxes,size=7.5,color=gray)
    axes[0].set_ylabel('Equal-tone relative difference')
    save(fig,'03_grid_shift')
def materialplot(g,title0,name):
    dat=rows(g+'_results');methods=arms(dat[0]['instrument'])
    fig,axes=plt.subplots(2,5,figsize=(10,5.82),gridspec_kw={'width_ratios':[1.,1.,1.,1.,.91]})
    title(fig,title0,'Each point is a test object. Vertical marks show medians. Dashed lines show individual thresholds.')
    fig.subplots_adjust(left=.157,right=.964,bottom=.112,top=.782,hspace=.59,wspace=.28)
    for i,b in enumerate(['II','III']):
        for j,(key,lab,cut) in enumerate([('fine_rel','Relative L2',.5),('fine_iou','Volume IoU',.5),('H1','Open ports',.30),('H2','Unseen tone',.30),('joint','Joint   /   Waves',None)]):
            a=axes[i,j];a.set_title(lab,fontsize=8.5,pad=7,loc='left')
            a.set_ylim(len(methods)-.47,-.53);a.spines['left'].set_visible(False)
            if j==0:
                a.set_yticks(range(len(methods)),[LABEL[m] for m in methods],size=7.3)
                a.tick_params(axis='y',length=0,pad=5)
                a.text(-.95,1.09,'Band '+b,transform=a.transAxes,weight='bold',size=10,color=N)
            else:a.set_yticks([])
            if cut is not None:
                a.axvline(cut,ls='--',lw=.8,c=V)
                if j>=2:
                    a.set_xscale('log')
                    a.set_xticks([.01,.1,1.],['.01','.1','1'])
                    allv=[float(r[key]) for r in dat]
                    a.set_xlim(min(.007,min(allv)*.82),max(1.5,max(allv)*1.12))
                elif j==0:
                    a.set_xlim(0,max(1.42,1.08*max(float(r[key]) for r in dat)));a.set_xticks([0,.5,1])
                else:a.set_xlim(-.025,1.025);a.set_xticks([0,.5,1])
                a.grid(color=light,axis='x',lw=.7)
            else:a.axis('off');a.set_xlim(0,1.)
            for k,m in enumerate(methods):
                vals=[r for r in dat if r['method']==m and r['band']==b]
                assert len(vals)==6
                color=T if m in ('VPD','Probe') else N
                if cut is not None:
                    values=[float(r[key]) for r in vals]
                    a.hlines(k,*a.get_xlim(),color=light,lw=.75,zorder=-10)
                    a.scatter(values,k+np.linspace(-.18,.18,6),s=11,alpha=.79,color=color,linewidths=0.)
                    a.vlines(np.median(values),k-.31,k+.31,color=color,lw=1.85)
                else:
                    for l,key2 in enumerate(('joint','waves')):
                        passed=sum(int(r[key2]) for r in vals)
                        a.text(.045+l*.54,k,f'{passed}/6',weight='bold',va='center',fontsize=8.4,color=color)
                        for z in range(6):
                            a.scatter(.252+l*.54+(z%3)*.065,k+(-.090 if z<3 else .09),s=9,marker='s',color=color if z<passed else light,edgecolors='none')
            a.tick_params(axis='x',labelsize=7.4)
    fig.text(.157,.034,'Lower is better for relative L2, H1 and H2.  Higher is better for IoU.  Counts use strict inequalities.',size=8,color=gray)
    save(fig,name)
def plot_hardware():
    d=rows('H_summary')
    ar=arms('ideal')
    for metric,desc,num in [('joint','All four criteria','08'),('waves','Both held-out responses','09')]:
        fig,ax=plt.subplots(1,4,figsize=(10.7,5.7))
        title(fig,desc+' under instrument error','Number of successful objects out of six     /     paired errors, same noise draw within each object')
        fig.subplots_adjust(left=.151,right=.971,top=.763,bottom=.231,wspace=.093)
        for j,(b,c) in enumerate([('II','raw'),('II','cal'),('III','raw'),('III','cal')]):
            a=ax[j];a.axis('off');a.set(xlim=(0,len(ar)),ylim=(len(HARD),0))
            a.set_title('Band '+b+'  ·  '+('Raw' if c=='raw' else 'Empty corrected'),fontsize=8.7,pad=9)
            for k,m in enumerate(ar):
                a.text(k+.6,len(HARD)+.12,LABEL[m],rotation=53,ha='right',va='top',size=7.6,
                       weight='bold' if m in ('VPD','Probe') else 'normal')
            for i,s in enumerate(HARD):
                if not j:a.text(-.11,i+.48,HD[i],va='center',ha='right',size=8.8)
                for k,m in enumerate(ar):
                    u=int(med(d,metric,instrument=s,method=m,band=b,input=c))
                    col=np.array(to_rgb(T if metric=='joint' else N))
                    v=(1.-col)*(1-u/6.)*.93+col
                    a.add_patch(plt.Rectangle((k+.025,i+.025),.95,.95,facecolor=v,lw=0))
                    a.text(k+.5,i+.5,str(u),ha='center',va='center',weight='bold',color='white' if u>=4 else N,size=9)
                if i in (1,4,6,8):a.axhline(i,color='white',lw=2.3)
        save(fig,num+'_hardware_'+metric)
def failures_plot():
    dat=rows('H_results')
    fig,ax=plt.subplots(1,2,figsize=(9.05,4.94))
    title(fig,'Where a corrected measurement still fails','VPD-12     /     empty-cavity correction     /     each square marks a missed criterion')
    fig.subplots_adjust(left=.17,right=.965,bottom=.175,top=.73,wspace=.135)
    for j,b in enumerate(['II','III']):
        a=ax[j]
        a.axis('off');a.set(xlim=(0,6),ylim=(10,0))
        a.set_title('Band '+b,loc='left',pad=8)
        for k in range(6):a.text(k+.50,10.24,'H%02d'%(k+1),ha='center',va='top',size=8.1)
        for i,s in enumerate(HARD):
            if not j:a.text(-.08,i+.5,HD[i],ha='right',va='center',size=8.2)
            for k in range(6):
                r=next(r for r in dat if bykey(r)==(s,b,'cal','VPD','H%02d'%(k+1)))
                for h,(metric,col) in enumerate(zip(['L2','IoU','H1','H2'],[N,T,O,V])):
                    u=metric in str(r['failed']).split('+')
                    a.add_patch(plt.Rectangle((k+.073+.219*h,i+.17),.196,.631,color=col if u else light,lw=0.))
    for j,(lab,col) in enumerate(zip(['Relative L2 ≥ 0.50','Volume IoU ≤ 0.50','H1 ≥ 0.30','H2 ≥ 0.30'],[N,T,O,V])):
        fig.text(.17+.206*j,.047,'■  '+lab,color=col,weight='bold',size=8)
    save(fig,'10_failure_modes')
def bias():
    d=rows('instrument_bias')
    fig,axes=plt.subplots(1,2,figsize=(8.5,4.7))
    title(fig,'What empty-cavity subtraction removes','Relative to the nominal scattered response     /     medians on six matched objects before inversion')
    fig.subplots_adjust(left=.17,right=.97,top=.75,bottom=.16,wspace=.13)
    for b,a in zip(['II','III'],axes):
        for i,s in enumerate(HARD[1:]):
            u,v=[med(d,k,band=b,instrument=s) for k in ('raw_error','calibrated_error')]
            a.hlines(i,u,v,color=gray,lw=1.)
            a.plot(u,i,'o',c=N,ms=5,label='Raw' if not i else '')
            a.plot(v,i,'D',c=T if v<u else V,ms=4.8)
        a.set_xscale('log');a.set_xlim(.009,28);a.set_ylim(8.55,-.6)
        a.set_yticks(range(9),HD[1:] if b=='II' else ['']*9)
        a.set_xticks([.01,.1,1,10],['.01','.1','1','10'])
        a.set_title('Band '+b,loc='left',pad=6);a.set_xlabel('Relative data difference')
        a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0)
        a.grid(color=light,axis='x');a.set_axisbelow(True)
    fig.legend(handles=[Line2D([0],[0],marker=m,lw=0,c=c,label=lab,ms=5) for c,m,lab in [(N,'o','Raw'),(T,'D','Smaller after subtraction'),(V,'D','Larger after subtraction')]],
               loc='upper right',bbox_to_anchor=(.978,.831),ncol=3)
    save(fig,'07_instrument_bias')
def paired_e():
    a=rows('E_results');b=rows('E0_results')
    fig,axes=plt.subplots(1,2,figsize=(8.7,4.05))
    title(fig,'Same objects in two cavities','Each line follows one object     /     original to extended cavity     /     independent free-voxel fits')
    fig.subplots_adjust(left=.091,right=.958,top=.75,bottom=.25,wspace=.24)
    limits=[float(r['fine_rel']) for r in a+b]
    for band,ax in zip(['II','III'],axes):
        ax.axhline(.5,ls='--',color=O,lw=.9)
        for k,m in enumerate(arms('long')):
            for i in range(1,7):
                u,v=[med(d,'fine_rel',method=m,object='E%02d'%i,band=band) for d in (b,a)]
                ax.plot([k-.21,k+.21],[u,v],c=gray,lw=.8,alpha=.62)
                ax.scatter([k-.21,k+.21],[u,v],s=12,color=[N,T],lw=.0)
        ax.set_xticks(range(5),['DBIM-LM','Rev-Hop','Fixed-12','VPD-12','Data-Driven\nVPD'],rotation=16,ha='right',size=7.3)
        ax.set_ylim(min(.3,min(limits)*.92),max(1.4,max(limits)*1.08));finish(ax)
        ax.set_title('Band '+band,loc='left')
    axes[0].set_ylabel('Relative L2');axes[1].legend(handles=[Line2D([0],[0],marker='o',c=c,lw=0,label=l) for c,l in [(N,'Original'),(T,'Extended')]],loc='upper right',ncol=2,bbox_to_anchor=(1.05,1.18))
    save(fig,'06_geometry_pairs')
def vectors():
    d=rows('Y_start_and_end')
    fig,ax=plt.subplots(1,2,figsize=(8.5,3.88))
    title(fig,'A positive initial direction is insufficient','Band II     /     80-cell Yee observations     /     six objects in a common order')
    fig.subplots_adjust(left=.112,right=.95,top=.715,bottom=.17,wspace=.31)
    for j,(k,lab,ticks) in enumerate([('initial_cosine','Initial cosine',(-.9,.9)),('fine_rel','Final relative L2',(.32,1.32))]):
        a=ax[j];a.set_title(['(a)   Projected truth direction','(b)   Native reconstruction error'][j],loc='left',pad=7)
        a.axvline([0,.5][j],ls='--',color=V,lw=1.)
        for h,(m,c,mark) in enumerate([('DBIM',N,'o'),('Frozen',O,'s'),('VPD',T,'D')]):
            x=[med(d,k,method=m,object='Y%02d'%i,band='II') for i in range(1,7)]
            a.scatter(x,np.arange(6)+(h-1)*.16,marker=mark,s=16,lw=.5,color=c,label=LABEL[m])
        a.set_ylim(5.5,-.55);a.set_yticks(range(6),['Y%02d'%i for i in range(1,7)])
        a.set_xlim(*ticks);a.set_xlabel(lab);finish(a)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.97,.875),ncol=3)
    save(fig,'11_direction_limits')
def generate(groups):
    if 'math'in groups:formal();resolution();mesh_shift()
    if 'Y'in groups:
        materialplot('Y','Transfer from the 80-cell Yee model','04_yee')
        vectors();atlas('Y',['yee']);atlas('Y60',['y60'])
    if 'YI'in groups:atlas('YI',['yie'])
    if 'E'in groups:
        materialplot('E','Free-voxel imaging in the extended cavity','05_extended')
        paired_e();atlas('E',['long']);atlas('E0',['twin'])
    if 'H'in groups:
        bias();plot_hardware();failures_plot();atlas('H',HARD)
if __name__=='__main__':generate(sys.argv[1:] or ['math','Y','E','H','YI'])
