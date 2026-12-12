"""All charts are drawn from archived complex arrays or raw CSV rows."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import cm
from matplotlib.colors import Normalize
from pmchwt import angular, Surface
from fit import DATA,ROOT,load,L,N
from audit import SCORE
from volume import SIDE3

FIG=ROOT/'figures'
TEAL='#007A72'
RED='#C45622'
INK='#162D46'
BLUE='#215C9F'
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','text.color':INK,
                      'axes.labelcolor':INK,'axes.titlecolor':INK,'axes.edgecolor':'#BCCBD4',
                      'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
                      'xtick.color':INK,'ytick.color':INK,'axes.grid':True,'grid.color':'#E3E9ED',
                      'axes.axisbelow':True,'savefig.facecolor':'white','figure.facecolor':'white'})


def read_table(name):
    return np.genfromtxt(DATA/f'{name}.csv',dtype=None,encoding='utf-8',names=True,delimiter=',')


def currents():
    """Reconstruct the two complex tangential surface currents in 3D."""
    key='mie_test_00_free'
    z=load(SCORE/(key+'.npz'))
    trace=load(DATA/'pmchwt_waves.npz')[key+'_traces'][...,0]  # source 0
    sp=Surface(z,L)
    th,ph=np.meshgrid(np.linspace(.005,np.pi-.005,65),np.linspace(0,2*np.pi,121))
    nodes=np.stack((np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)),-1)
    n=nodes.reshape(-1,3)
    jfields=[]
    for section in np.array_split(n,24):
        angular_basis=np.stack([angular(sp.ell,sp.m,section,np.broadcast_to(axis,section.shape))
                                for axis in np.eye(3)],axis=-1)
        e,j=np.einsum('plna,plq->qna',angular_basis,trace)
        jfields.append(np.stack((j,-np.cross(section,e))))
    currents=np.concatenate(jfields,axis=1)
    np.savez_compressed(DATA/'surface_currents_00.npz',n=n,scaled_J=currents[0],M=currents[1],
                        tx=z['tx'][0],pol=z['tx_pol'][0])
    assert np.max(abs(np.sum(currents*n,axis=-1)))<1e-11
    mag=np.linalg.norm(currents,axis=-1).reshape((2,)+th.shape)
    fig=plt.figure(figsize=(9,4.05))
    vmax=np.ceil(mag.max()*2)*.5
    norm=Normalize(0,vmax)
    for i,label in enumerate((r'$\eta_0\,|\hat n\times H|$',r'$|{-\hat n\times E}|$')):
        ax=fig.add_axes([.03+.425*i,.09,.398,.775],projection='3d')
        ax.plot_surface(*nodes.transpose(2,0,1),facecolors=cm.viridis(norm(mag[i])),
                        rstride=1,cstride=1,linewidth=0,shade=False,antialiased=False)
        ax.set_box_aspect((1,1,1),zoom=1.29)
        ax.set_axis_off()
        ax.view_init(elev=23,azim=-36)
        ax.set_title(label,fontsize=13,pad=-8)
    cb=fig.colorbar(cm.ScalarMappable(norm=norm,cmap='viridis'), cax=fig.add_axes([.9,.23,.015,.48]))
    cb.ax.set_title('V/m',pad=8,fontsize=9)
    fig.text(.03,.935,'Dual surface currents recovered from noisy far fields',weight='bold',size=13)
    fig.text(.03,.045,'Sphere 00    /    Incident wave along +z, polarized along +y    /    Unit amplitude    /    Same color scale',size=9)
    fig.savefig(FIG/'surface_currents.png',dpi=200,bbox_inches='tight')
    plt.close(fig)


def planes():
    sols=[load(DATA/(name+'_sealed.npz')) for name in ('pmchwt','fft')]
    fig,axes=plt.subplots(12,9,figsize=(9.2,12.7))
    fig.subplots_adjust(left=.078,bottom=.057,right=.99,top=.921,wspace=.05,hspace=.10)
    # True-center cuts on a fixed physical field of view. All displacements
    # measured relative to the same target center, never the recovered center.
    axis=np.linspace(-.30,.30,161)
    a,b=np.meshgrid(axis,axis)
    h=SIDE3/N
    for i in range(12):
        key=f'mie_test_{i:02d}_free'
        q=load(SCORE/(key+'.npz'))
        truth=np.r_[q['radius'],q['eps'].real,q['eps'].imag,q['center']]
        params=[truth]+[s[key+'_params'] for s in sols]
        for row,par in enumerate(params):
            for j,ij in enumerate([(0,1),(0,2),(1,2)]):
                vec=np.zeros(a.shape+(3,))
                vec[...,ij[0]]=a
                vec[...,ij[1]]=b
                diff=vec+truth[3:]-par[3:]
                if row==2:
                    diff=h*(np.floor(diff/h)+.5)
                value=(np.linalg.norm(diff,axis=-1)<par[0])*(par[1]-1)
                ax=axes[i,row*3+j]
                art=ax.imshow(value,cmap='inferno',vmin=0,vmax=12,origin='lower',interpolation='nearest')
                ax.set_xticks([])
                ax.set_yticks([])
                if row+j==0:
                    ax.set_ylabel(f'{i:02d}',rotation=0,ha='right',va='center',labelpad=8)
                if i==0:
                    ax.set_title(('xy','xz','yz')[j],size=8,pad=3)
                for spine in ax.spines.values():
                    spine.set_visible(False)
    for x,title in zip([.23,.535,.84],['Continuous truth','Surface fit','FFT fit on moving cells']):
        fig.text(x,.955,title,ha='center',weight='bold',size=10)
    fig.text(.04,.98,'Real contrast through each true center',size=12,weight='bold')
    for x in [.38,.686]:
        fig.add_artist(Line2D([x,x],[.05,.97],transform=fig.transFigure,color='white',lw=3))
    fig.text(.08,.021,'Each view spans 0.60 λ × 0.60 λ',size=9)
    fig.colorbar(art,cax=fig.add_axes([.5,.029,.43,.009]),orientation='horizontal',ticks=np.arange(0,13,2))
    fig.text(.445,.031,r'Re $\chi$',size=9)
    fig.savefig(FIG/'sphere_slices.png',dpi=180,bbox_inches='tight')
    plt.close(fig)


def summary():
    s,f=[read_table(method+'_scores') for method in ('pmchwt','fft')]
    assert len(s)==len(f)==12 and np.array_equal(s['id'],f['id'])
    ps,pf=[read_table(method+'_fixed') for method in ('pmchwt','fft')]
    fig,axs=plt.subplots(2,2,figsize=(10.1,7))
    fig.subplots_adjust(left=.088,right=.977,bottom=.086,top=.849,wspace=.285,hspace=.44)
    fig.text(.025,.957,'Twelve displaced dielectric spheres',size=15,weight='bold')
    fig.text(.025,.916,'Independent Mie data    /    Dual polarization    /    Six real parameters    /    63 fitted and 97 held-out complex samples',size=9)
    ax=axs[0,0]
    ax.set_title('A    Fixed geometry and material',loc='left',pad=9)
    for rows,c,label,marker,sub in [(ps,TEAL,'Surface','o',1),(pf,RED,'FFT','s',1),(pf,BLUE,'FFT, volume fraction','D',8)]:
        x=[];y=[]
        for g in np.unique(rows[rows['subcell']==sub]['grid']):
            t=rows[(rows['grid']==g)&(rows['subcell']==sub)]
            x.append(np.median(t['dof']))
            y.append(np.median(t['clean_rel']))
            ax.vlines(x[-1],t['clean_rel'].min(),t['clean_rel'].max(),colors=c,lw=1.2,alpha=.85)
        ax.plot(x,y,marker=marker,color=c,label=label,ms=4.5,lw=1.8)
    ax.set_xscale('log');ax.set_yscale('log')
    ax.set_ylim(1e-16,6)
    ax.set_yticks(10.**np.arange(-15,1,3))
    ax.set_xlabel('Active complex unknowns per source')
    ax.set_ylabel('Relative complex-field error')
    ax.legend(loc='lower left',frameon=False,fontsize=8)
    x=np.arange(12)
    for ax,field,title,ylabel,log in [(axs[0,1],'chi_rel_l2','B    Continuous sphere decoding',r'Relative $L^2$ error in $\chi$',True),
                                       (axs[1,0],'vol_ratio','C    Reconstructed volume','Volume / true volume',False),
                                       (axs[1,1],'held_noisy','D    Held-out wave residuals','Complex RMS / σ',True)]:
        ax.set_title(title,loc='left',pad=9)
        if log: ax.set_yscale('log')
        ax.vlines(x,s[field],f[field],colors='#ACBCC5',lw=1.4)
        if field=='vol_ratio':
            ax.axhline(1,color=INK,lw=1,ls='--')
        if field=='held_noisy':
            ax.axhline(s['held_gate95'][0],color=INK,lw=.9,ls='--')
        ax.plot(x,s[field],'o',color=TEAL,label='Surface, L = 8',ms=4.5)
        ax.plot(x,f[field],'s',color=RED,label='FFT, n = 16',ms=4.5)
        if field=='vol_ratio':
            ax.plot(x,f['voxel_vol_ratio'],'+',ms=7,mew=1.4,color=BLUE,label='FFT voxel mask')
            ax.legend(loc='best',ncol=1,fontsize=7,frameon=True)
        ax.set_xticks(x,[f'{i:02d}' for i in x],fontsize=8)
        ax.set_xlabel('Sphere ID')
        ax.set_ylabel(ylabel)
    fig.savefig(FIG/'surface_vs_fft.png',dpi=200)
    plt.close(fig)


if __name__=='__main__':
    currents()
    planes()
    summary()
