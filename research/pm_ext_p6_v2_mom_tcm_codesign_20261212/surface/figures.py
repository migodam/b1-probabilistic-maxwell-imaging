"""Reproduce all figures from the chosen endpoints and offline arrays."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.lines import Line2D
from common import *
from score import sealed
from pmchwt import piola

INK='#162b3a'
BLUE='#006d81'
ORANGE='#c74f12'
GRAY='#536a77'
PAPER='#ffffff'
mpl.rcParams.update({'figure.facecolor':PAPER,'font.family':'DejaVu Sans','font.size':10,
    'axes.labelcolor':INK,'axes.edgecolor':'#93a4ac','text.color':INK,
    'axes.titleweight':'bold','xtick.color':INK,'ytick.color':INK,'axes.linewidth':.65,
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
    'xtick.direction':'out','ytick.direction':'out','pdf.fonttype':42})
def save(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(FIG/f'{name}.{ext}',dpi=210,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
def read(name):
    with (DATA/f'{name}.csv').open() as f: return list(csv.DictReader(f))

def render_slices(frozen):
    fig=plt.figure(figsize=(14.6,8.55))
    sch=fig.add_gridspec(6,15,width_ratios=[1,1,1,.2,1,1,1,.2,1,1,1,.2,1,1,1],
                         hspace=.063,wspace=.058,left=.04,right=.985,top=.875,bottom=.075)
    titles=['Reference shape','PMCHWT   |   L = 6','FFT-VIE   |   16³, fitted shape','FFT-VIE   |   16³, voxel output']
    cmap=mpl.colormaps['cividis'].copy()
    tint=mpl.colors.Normalize(1.,5.)
    extent=[-.12,.12,-.12,.12]
    v=(np.arange(200)+.5)/200*.24-.12
    xx,yy=np.meshgrid(v,v,indexing='xy')
    origins={}
    for i,key in enumerate(IDS):
        t=load(OFFLINE/(key+'.npz'))
        for group,(p,eps) in enumerate([(t['p'],t['eps'])]+[(frozen[arm]['geometry'][i],frozen[arm]['eps'][i]) for arm in ['S6','V16','V16']]):
            for plane,(j,k,l,tag) in enumerate([(0,1,2,'XY'),(0,2,1,'XZ'),(1,2,0,'YZ')]):
                xyz=np.empty((len(v)**2,3))
                xyz[:,j],xyz[:,k],xyz[:,l]=xx.ravel(),yy.ravel(),t['p'][2+l]
                centers=(np.floor((xyz+.12)/.015)+.5)*.015-.12
                value=1+(float(eps.real)-1)*occupancy(centers if group==3 else xyz,p).reshape(xx.shape)
                ax=fig.add_subplot(sch[i,4*group+plane])
                im=ax.imshow(value,origin='lower',extent=extent,interpolation='none',cmap=cmap,norm=tint)
                if group:
                    ref=occupancy(xyz,t['p']).reshape(xx.shape)
                    ax.contour(xx,yy,ref,[.5],colors='white',linewidths=.6,alpha=.93)
                ax.set_xticks([]);ax.set_yticks([])
                for part in ax.spines.values(): part.set_visible(False)
                if i==0:
                    origins[group,plane]=ax.get_position().x0+ax.get_position().width/2
                    ax.set_title(tag,fontsize=9,pad=4,weight='normal',color=GRAY)
                if group==plane==0: ax.set_ylabel(f'{i+1:02d}',rotation=0,labelpad=12,va='center',weight='bold')
    for j,lab in enumerate(titles):
        fig.text(origins[j,1],.92,lab,ha='center',fontsize=12,weight='bold',color=[INK,BLUE,ORANGE,ORANGE][j])
    fig.text(.04,.975,'Six independent materials  /  orthogonal sections through the true center',fontsize=15,weight='bold')
    fig.text(.04,.026,'Each square spans 0.24λ.  White curves trace the reference boundary.',fontsize=10,color=GRAY)
    cax=fig.add_axes([.675,.032,.30,.017])
    cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[1,2,3,4,5])
    cb.outline.set_visible(False)
    fig.text(.662,.036,r'$\mathrm{Re}\,\varepsilon_r$',ha='right',va='center',fontsize=11)
    save(fig,'star_slices')

def render_currents():
    # First subject, first training load code and first driven physical port.
    t=load(OFFLINE/(IDS[0]+'.npz'))
    p=t['p']
    _,ii=engine.network(t['z'],A,TUNE,CFG['off'])
    v=t['state']@ii[0,:,0]
    th,phi=np.meshgrid(np.linspace(np.pi,0,63),np.linspace(0,2*np.pi,125),indexing='ij')
    u=np.stack([np.sin(th)*np.cos(phi),np.sin(th)*np.sin(phi),np.cos(th)],-1).reshape(-1,3)
    g,dg=shape(u,p)
    J=g*la.norm(g[:,None]*u-(dg-(u*dg).sum(1)[:,None]*u),axis=1)
    xyz,b,_=piola(u,p,8)
    pos=p[2:5]+p[1]*xyz
    trans=np.moveaxis(pos.reshape(th.shape+(3,)),2,0)
    currents=np.array([la.norm(np.einsum('tia,i->ta',b,w),axis=1)/(p[1]*J) for w in np.split(v,2)])
    current_db=20*np.log10(np.maximum(currents/currents.max(),1e-9))
    cmap=mpl.colormaps['inferno']
    norm=mpl.colors.Normalize(-25,0,clip=True)
    fig=plt.figure(figsize=(12.3,4.75))
    fig.text(.012,.953,'Near-field drive  /  star 01, load code 0, physical port 2',weight='bold',fontsize=14)
    mesh,_,_=engine.structure(CFG['g'],ns=14,width=2)
    faces=mesh.vertices[mesh.faces]
    col=['#e57633' if i in A else '#80a0af' for i in range(12)]
    for j,title in enumerate(['(a)   Twelve finite RWG strips',r'(b)   Electric current   $|\eta_0\,\mathbf{J}|$',r'(c)   Magnetic current   $|\mathbf{M}|$']):
        ax=fig.add_axes([j/3,.124,.33,.746],projection='3d',proj_type='ortho',computed_zorder=True)
        ax.set_axis_off();ax.view_init(28,-53);ax.set_box_aspect([1,1,1],zoom=1.35)
        if j==0:
            surf=ax.plot_surface(*trans,color='#254d5d',linewidth=0,shade=True,rstride=1,cstride=1)
            surf.set_rasterized(True)
            for i,chunk in enumerate(np.split(faces,12)):
                color='#bb3600' if i==2 else col[i]
                ax.add_collection3d(Poly3DCollection(chunk,facecolors=color,edgecolors='#294258',alpha=.88,lw=.23))
            c=np.zeros(3);rad=.212
            st=engine.stations(CFG['g'])[0]
            ax.text(*(st[2]+[0,0,.184]),'2',ha='center',color=ORANGE,weight='bold',fontsize=12)
        else:
            values=current_db[j-1].reshape(th.shape)
            surf=ax.plot_surface(*trans,facecolors=cmap(norm(values)),shade=False,linewidth=0,
                                 antialiased=False,rstride=1,cstride=1)
            surf.set_rasterized(True)
            c=p[2:5];rad=.094
        for comp,k in enumerate(['x','y','z']): getattr(ax,'set_'+k+'lim')(c[comp]-rad,c[comp]+rad)
        fig.text((j+.49)/3,.856,title,ha='center',weight='bold',fontsize=11.8)
    fig.legend(handles=[Line2D([],[],color=col[2],lw=5,label='Active'),Line2D([],[],color=col[0],lw=5,label='Parasitic')],
               loc='center',bbox_to_anchor=(.16,.067),ncol=2)
    cax=fig.add_axes([.417,.077,.505,.028])
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm,cmap),cax=cax,orientation='horizontal')
    cb.outline.set_visible(False);cb.set_label('Magnitude relative to the joint peak (dB)',labelpad=1)
    save(fig,'dual_currents')

def render_summary():
    score=read('scores')
    cross=read('cross')
    fig,grid=plt.subplots(2,2,figsize=(10.8,7.15))
    fig.subplots_adjust(left=.08,right=.982,top=.86,bottom=.09,hspace=.49,wspace=.23)
    fig.text(.05,.963,'Six non-spherical targets  /  paired near-field results',weight='bold',fontsize=15)
    fig.text(.05,.91,'The metal array is fixed at 816 RWG functions.  The two main inverse solvers select identical geometry indices.',color=GRAY)
    arms=['S4','S6','V12','V16','V16_fraction']
    colors=['#619aa4',BLUE,'#eb9960',ORANGE,'#6a638e']
    labels=['S4','S6','V12','V16','V16, fill']
    def series(matrix,k,field,arm):
        return np.array([float(next(r for r in matrix if r['id']==key and r[k]==arm)[field]) for key in IDS])
    x=np.arange(1,7)
    for ax in grid.flat:
        ax.grid(axis='y',lw=.6,color='#dbe2e7')
        ax.set_axisbelow(True)
    ax=grid[0,0]
    for j,(arm,c,label) in enumerate(zip(arms,colors,labels)):
        err=100*series(cross,'kind','train_rel',arm)
        ax.scatter(np.linspace(-.146,.146,6)+j,err,marker='o',s=28,color=c)
        ax.plot([j-.28,j+.28],[np.median(err)]*2,lw=1.7,color=c)
    ax.set_xticks(np.arange(5),labels)
    ax.set_title('(a)   Forward error at the true geometry',loc='left',pad=9)
    ax.set_ylabel(r'Active $\Delta S$ error (%)')
    ax.set_yscale('log')
    ax=grid[0,1]
    for j,(arm,c,label) in enumerate(zip(arms,colors,labels)):
        val=series(cross,'kind','dof',arm)
        ax.plot(np.linspace(-.16,.16,6)+j,val,'o',ms=5,color=c)
        ax.plot([j-.28,j+.28],[np.median(val)]*2,lw=1.7,color=c)
    ax.set_xticks(np.arange(5),labels)
    ax.set_title('(b)   Dielectric unknowns before reduction',loc='left',pad=9)
    ax.set_ylabel('Complex coefficients')
    ax.set_yscale('log')
    for ax,field,title,lab in [(grid[1,0],'chi','(c)   Fitted continuous material',r'Relative $L^2$ error (%)'),
                               (grid[1,1],'held_rel','(d)   Hidden matched ports',r'Clean $\Delta S$ error (%)')]:
        vals=[series(score,'arm',field,arm)*100 for arm in ['S6','V16']]
        ax.vlines(x,*vals,colors='#7e8e97',lw=1.4)
        ax.plot(x,vals[1],marker='s',color=ORANGE,mfc='none',ms=7.8,mew=1.4,ls='',label='FFT-VIE 16³')
        ax.plot(x,vals[0],marker='o',color=BLUE,ms=5,ls='',label='PMCHWT L = 6')
        ax.set_title(title,loc='left',pad=9)
        ax.set_ylabel(lab);ax.set_xticks(x,[f'{i:02d}' for i in x]);ax.set_xlabel('Material ID')
        ax.set_xlim(.52,6.48)
    ax=grid[1,0]
    ax.set_ylim(20.5,33.8)
    ax.legend(ncol=2,loc='upper center',fontsize=9,columnspacing=1.1,handletextpad=.4)
    save(fig,'surface_vs_fft')

def render_metal():
    rows=read('feed')
    fig,axes=plt.subplots(1,3,figsize=(13.2,4.3))
    fig.subplots_adjust(left=.06,right=.985,top=.79,bottom=.24,wspace=.33)
    fig.text(.03,.95,'Metal refinement  /  isolated strip and coupled 12-port array',weight='bold',fontsize=15)
    fig.text(.03,.887,'Panels a–b use a 38 × 8 reference per feed.  Panel c compares consecutive grids with the same L = 6 dielectric.',color=GRAY)
    sel=[(10,1),(14,2),(18,3),(22,4),(26,5),(30,6),(34,7)]
    for ax,tag,name,scl in [(axes[0],'delta_gamma',r'(a)   Feed-plane reflection change',1),
                           (axes[1],'delta_E',r'(b)   Unit-current near field',100)]:
        for gap,c,marker,lab in [(0.,INK,'o','Center line'),(.012,BLUE,'s','0.012λ band'),(.024,ORANGE,'^','0.024λ band')]:
            y=[float(next(r for r in rows if float(r['gap'])==gap and int(r['n'])==n and int(r['width'])==w)[tag])*scl for n,w in sel]
            ax.plot(np.arange(len(y)),y,marker=marker,color=c,label=lab,ms=4,lw=1.5)
        ax.set_xticks(np.arange(len(y)),[str(n)+'×'+str(w) for n,w in sel],fontsize=8.5,rotation=25)
        ax.set_yscale('log');ax.set_title(name,loc='left',pad=8,fontsize=11)
        ax.set_ylabel(r'$|\Gamma-\Gamma_{\rm ref}|$' if scl==1 else r'Relative error (%)')
        ax.set_xlim(-.25,6.25)
    cross=read('cross')
    metal=read('metal22')
    pairs=[[r for r in cross if r['kind']==arm] for arm in ['metal10x1','metal18x3']]
    pairs.append([r for r in metal if r['compare_to']=='18x3'])
    ax=axes[2]
    x=np.arange(3)
    for prop,off,c,lab in [('train_rel',-.18,INK,'Own empty response'),('calibrated_train',.18,BLUE,'Common empty impedance')]:
        y=np.array([[float(r[prop])*100 for r in q] for q in pairs])
        ax.plot(x+off,np.median(y,axis=1),marker='o' if off<0 else 's',ms=7,ls='',color=c,label=lab)
        ax.vlines(x+off,y.min(axis=1),y.max(axis=1),lw=1.7,color=c)
    ax.set_xlim(-.48,2.48)
    ax.set_ylim(.68,146)
    ax.set_xticks(x,['10×1 vs 14×2','18×3 vs 14×2','22×4 vs 18×3'],fontsize=8.5,rotation=18)
    ax.set_title(r'(c)   Active $\Delta S$ across metal grids',loc='left',pad=8,fontsize=11)
    ax.set_yscale('log');ax.set_ylabel('Relative change (%)')
    for ax in axes:
        ax.grid(axis='y',lw=.6,color='#dbe2e7')
        ax.set_axisbelow(True)
    for ax,n,bx in [(axes[0],3,.34),(axes[2],2,.846)]:
        handles,labels=ax.get_legend_handles_labels()
        fig.legend(handles,labels,ncol=n,loc='lower center',bbox_to_anchor=(bx,-.012),fontsize=9.2,columnspacing=1.25,handletextpad=.55)
    save(fig,'metal_mesh')

if __name__=='__main__':
    bank=sealed()
    render_slices(bank)
    render_currents()
    render_summary()
    render_metal()
