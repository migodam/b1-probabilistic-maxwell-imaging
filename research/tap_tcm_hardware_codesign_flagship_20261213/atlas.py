"""Vector sections and independent marching tetrahedra. No fit smoothing."""
import os,sys,json,csv,itertools
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import design as d,acquire,specimens
from pathlib import Path
F=d.ROOT/'figures'
F.mkdir(exist_ok=True)
ink='#162e47';teal='#00796e';gold='#d7822d';blue='#2668a0'
COL={'S1':blue,'S2':gold,'S3':teal,'VV':'#7f5f9d'}
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':ink,'axes.edgecolor':'#92a4ae','xtick.color':ink,'ytick.color':ink,'text.color':ink,'font.size':9,'font.family':'DejaVu Sans'})
cm=mpl.colors.LinearSegmentedColormap.from_list('contrast',['#eef4f7','#acdadd','#339b9c','#185b80','#1c2749','#c95739','#f4b449'])
def rows(p):return list(csv.DictReader(Path(p).open()))
def save(fig,name,dpi=164):
    for ext in ['.pdf','.png']:fig.savefig(F/(name+ext),dpi=dpi,bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)
def families(key):
    if key=='old':return ['Historical']*6
    x,order=specimens.make(int((d.DATA/'offline'/('seed.txt' if key=='new' else 'confirm_seed.txt')).read_text()),True)
    np.testing.assert_array_equal(x,acquire.truth(key)[0])
    return [['Core / shell','Hollow','Separated','Warped'][j//2] for j in order]
def case(arm,key,k):
    if arm=='truth':return acquire.truth(key)[0][k]
    if arm.startswith('shape'):
        a=np.load(d.ROOT/f'shape/data/{arm[-2:]}_{key}/{k+1:02d}.npz')
        return a['x']
    loss='n10' if arm=='S3fine' else ('corrected' if arm=='VVstrong' else 'primary')
    x=np.load(d.DATA/f'fits/{arm[:2]}_main_{key}_{loss}_empty/{k+1:02d}.npz')['x']
    return x.reshape((round(x.size**(1/3)),)*3)
def mesh(A,level=.30):
    # Six consistently oriented tetrahedra sharing the long diagonal of each cell.
    n=len(A)
    g=np.pad(A,1)
    xyz=np.indices(g.shape).reshape(3,-1).T
    p=(xyz-.5)/n-.5
    strides=np.array([(n+2)**2,n+2,1])
    base=np.indices((n+1,)*3).reshape(3,-1).T@strides
    T=np.array([[0,i,i+j,i+j+k] for i,j,k in itertools.permutations(strides)])
    ids=(base[:,None,None]+T).reshape(-1,4)
    v=g.ravel()[ids]
    tag=(v>=level)@np.array([1,2,4,8])
    faces=[]
    for mask in range(1,15):
        inds=ids[tag==mask]
        if not len(inds):continue
        front=[i for i in range(4) if (mask>>i)&1]
        back=[i for i in range(4) if i not in front]
        e=list(itertools.product(front,back))
        q=[]
        for i,j in e:
            a,b=inds[:,i],inds[:,j]
            t=(level-g.ravel()[a])/(g.ravel()[b]-g.ravel()[a])
            q.append(p[a]+t[:,None]*(p[b]-p[a]))
        q=np.array(q).transpose(1,0,2)
        faces.append(q[:,[0,1,2]])
        if len(e)==4:faces.append(q[:,[1,2,3]])
    return np.concatenate(faces) if faces else np.empty((0,3,3))
def iso(ax,x):
    V=np.array([1.5,-2.6,1.6]);V/=np.linalg.norm(V)
    U=np.cross([0,0,1],V);U/=np.linalg.norm(U)
    R=np.column_stack((U,np.cross(V,U),V))
    for k in range(3):
        for signs in itertools.product([-.5,.5],repeat=2):
            pts=np.insert([signs,signs],k,[-.5,.5],axis=1)@R
            ax.plot(*pts[:,:2].T,lw=.35,c='#c1cfd5',zorder=0)
    P=mesh(x)@R
    N=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0])
    N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-13)
    N*=np.where(N[:,2:]<0,-1,1)
    light=np.clip(N@[-.45,.72,.54],0,1)
    z=P[:,:,2].mean(axis=1);order=np.argsort(z)
    u=np.clip(.08+.7*light+.2*N[:,2]+.16*z,0,1)
    color=plt.get_cmap('PuBuGn')(.96-.70*u)
    ax.add_collection(PolyCollection(P[order,:,:2],facecolors=color[order],edgecolors='face',linewidths=.14))
    ax.set(xlim=(-.77,.77),ylim=(-.81,.81),aspect='equal')
    ax.axis('off')
def page(key,j,labels,types):
    ref=case('truth',key,j)
    n=len(ref);coords=(np.indices(ref.shape).reshape(3,-1)+.5)@ref.ravel()/ref.sum()/n
    fg=plt.figure(figsize=(8.4,8.5))
    G=fg.add_gridspec(5,4,left=.128,right=.99,top=.887,bottom=.09,wspace=.055,hspace=.065,width_ratios=[1,1,1,1.4])
    fg.text(.018,.958,labels[j]+'   /   '+types[j],fontsize=16,fontweight='bold')
    fg.text(.018,.925,'Field of view   23.98 mm      |      continuous contrast on a fixed scale      |      surface at χ = 0.30',fontsize=9)
    for i,arm in enumerate(['truth','VV','S1','S2','S3']):
        x=case(arm,key,j)
        for m,axis in enumerate([2,1,0]):
            ax=fg.add_subplot(G[i,m]);idx=int(coords[axis]*len(x))
            plane=x.take(idx,axis=axis)
            im=ax.pcolormesh(plane.T,cmap=cm,vmin=0,vmax=2.4,edgecolors='face',linewidth=.02)
            ax.set(aspect=1,xticks=[],yticks=[])
            for s in ax.spines.values():s.set_visible(False)
            if i==0:ax.set_title(['XY','XZ','YZ'][m]+'     '+['z','y','x'][m]+f' = {(coords[axis]-.5)*23.9834:+.2f} mm',fontsize=8.6)
            if m==0:
                a='Ref.' if not i else arm
                ax.text(-.22,.61,a,transform=ax.transAxes,ha='right',weight='bold',fontsize=12,color=COL.get(arm,ink))
                ax.text(-.22,.47,f'{len(x)}³',transform=ax.transAxes,ha='right')
                if i:
                    met=d.geometry(x,ref)
                    ax.text(-.22,.27,"L²  %.3f\nIoU  %.3f"%(met['rel'],met['IoU']),transform=ax.transAxes,ha='right',fontsize=8)
        ax=fg.add_subplot(G[i,3])
        if i==0:ax.set_title('Isosurface',fontsize=9)
        iso(ax,x)
    bar=fg.add_axes([.15,.048,.57,.016]);fg.colorbar(im,cax=bar,orientation='horizontal',ticks=[0,.3,.6,1.2,1.8,2.4])
    fg.text(.745,.05,'χ  =  εᵣ − 1')
    return fg
def plate(key):
    typ=families(key)
    X,names=acquire.truth(key)
    with PdfPages(F/('atlas_'+key+'.pdf')) as pages:
        for k in range(len(X)):
            fig=page(key,k,names,typ)
            pages.savefig(fig);fig.savefig(F/f'{key}_{k+1:02d}.png',dpi=142)
            plt.close(fig)
    arms=['truth','VV','S1','S2','S3']
    fig,axs=plt.subplots(len(X),7,figsize=(10.3,1.33*len(X)+1),gridspec_kw=dict(width_ratios=[1,1,1,1,1,1.28,1.28]))
    fig.subplots_adjust(left=.118,right=.992,bottom=.06,top=.933,wspace=.035,hspace=.05)
    for j,ref in enumerate(X):
        i0=(np.arange(len(ref))+.5)@ref.sum((0,1))/ref.sum()/len(ref)
        for i,arm in enumerate(arms):
            x=case(arm,key,j);ax=axs[j,i]
            im=ax.pcolormesh(x[:,:,int(i0*len(x))].T,cmap=cm,vmin=0,vmax=2.4,edgecolors='face',linewidth=.02)
            ax.axis('off');ax.set_aspect('equal')
            if i==0:ax.text(-.1,.5,f'{j+1:02d}\n{typ[j]}',va='center',ha='right',transform=ax.transAxes,fontsize=9)
        for i,arm in enumerate(('truth','S3')):iso(axs[j,5+i],case(arm,key,j))
    for a,name in zip(axs[0],['Ref.  '+str(len(X[0]))+'³','VV   8³','S1   8³','S2   8³','S3   8³','Ref.  χ = .30','S3  χ = .30']):
        a.set_title(name,weight='bold',fontsize=10)
    fig.text(.022,.982,dict(old='Historical materials',new='First blind cohort',confirm='Independent confirmation')[key]+'   /   XY cuts at reference centroid',weight='bold',fontsize=14)
    bar=fig.add_axes([.14,.03,.52,.013]);fig.colorbar(im,cax=bar,orientation='horizontal',ticks=[0,.30,.60,1.2,1.8,2.4])
    fig.text(.69,.03,'Contrast  χ     /     23.98 mm box')
    save(fig,'plate_'+key)
if __name__=='__main__':
    for key in ['new','confirm','old']:plate(key)

