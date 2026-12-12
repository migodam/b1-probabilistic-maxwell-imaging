"""Paper plots drawn only from archived numbers, fields and currents."""
from inversion import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib import cm
FIG=ROOT/'figures'
COL={'closed':'#17496b','mixed':'#c15020','open':'#6394a7','tight':'#018370','cal':'#684591','point':'#ba7427'}
NAMES={'closed':'Original box','mixed':'Staggered box','open':'Original, no walls','tight':'Staggered, no walls','cal':'Ball-matched','point':'Calibrated point'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titleweight':'bold','axes.titlesize':11,
        'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#647985','axes.titlecolor':'#15334a',
        'axes.labelcolor':'#243f51','xtick.color':'#304759','ytick.color':'#304759','pdf.fonttype':42,
        'legend.frameon':False,'image.interpolation':'nearest','figure.dpi':110,'savefig.dpi':185})
def read(file):return list(csv.DictReader((OUT/file).open()))
def save(fig,key):
    for ext in ('png','pdf'):fig.savefig(FIG/(key+'.'+ext),bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
def axisstyle(ax):
    ax.set_axisbelow(True);ax.grid(True,alpha=.22,color='#94aab6',linewidth=.7)
def layout():
    fig,axs=plt.subplots(2,2,figsize=(11.3,8),layout='constrained',gridspec_kw={'width_ratios':[.85,1.25]})
    for i,name in enumerate(['closed','mixed']):
        a=axs[i,0]
        d=setup()[name]
        a.add_patch(Rectangle(-DIMS[:2]/2,*DIMS[:2],facecolor='#f8fafc',ec='#264458',lw=1.8))
        a.add_patch(Rectangle((-.12,-.12),.24,.24,facecolor='#e3f3ee',ec='#358272',ls='--'))
        a.text(0,0,'ROI\n0.24 λ',color='#266953',ha='center',va='center')
        pts,v,w=stations(d['g'])
        for j,(x,y,z) in enumerate(pts):
            c='#b24820' if j in d['active'] else '#17496b'
            a.scatter(x,y,color=c,s=95,marker='D' if j in d['active'] else 'o')
            sign=np.sign([x,y])*(abs(np.array([x,y]))==d['g']['r'])
            a.text(x+.052*sign[0],y+.045*sign[1],str(j),ha='center',va='center',color=c,weight='bold',size=9)
        a.set(xlim=(-.40,.40),ylim=(-.35,.35),aspect='equal',xticks=[-.3,0,.3],yticks=[-.3,0,.3],ylabel='y / λ')
        a.set_xlabel('x / λ');a.set_title(f"({'ab'[i]})  {NAMES[name]}   ·   r = {d['g']['r']:.3f} λ",loc='left')
        a.spines[:].set_visible(False)
        if i==0:a.legend(handles=[Line2D([],[],marker=m,ls='',color=c,label=l) for m,c,l in
                  [('D','#b24820','Driven'),('o','#17496b','Switched')]],ncol=2,loc='upper center',bbox_to_anchor=(.5,1.005),fontsize=8,frameon=True,framealpha=1,edgecolor="white",borderpad=.16)
    a=axs[0,1]
    for name in ('closed','open','tight','mixed'):
        s=np.load(OUT/f'modes_{name}.npz')['sv']
        a.semilogy(np.arange(1,126),s,lw=2.1,color=COL[name],label=NAMES[name]+'   '+str(sum(s>=1)))
    a.axhline(1,color='#2f3747',ls=':',lw=1.5)
    a.set(xlim=(1,90),ylim=(.001,2e3),xlabel='Ordered real material direction',ylabel='Whitened singular value')
    a.set_title('(c)  Full port-loaded modal spectrum',loc='left');a.legend(fontsize=9,loc='upper right');axisstyle(a)
    a=axs[1,1]; data=read('ablate.csv');ix=['0000','0001','0100','1000','1100','1110','1111']
    x=np.arange(len(ix))
    for key,cc,off,label in [('rank','#176084',-.19,'Actual'),('equal_base','#d57339',.19,'Equal Jacobian norm')]:
        h=[int(next(r[key] for r in data if r['k']==k)) for k in ix]
        bars=a.bar(x+off,h,.36,color=cc,label=label);a.bar_label(bars,fontsize=8,padding=2)
    a.set_xticks(x,['Base','Bias','Shift','Inward','Inward\n+ shift','+ feeds','+ bias'],fontsize=9)
    a.set(ylabel='Detectable directions',ylim=(0,82),xlabel='Single changes at left, cumulative changes from Inward')
    a.set_title('(d)  Fixed power, code count and noise',loc='left');a.legend(ncol=2,fontsize=9,loc='upper left');axisstyle(a)
    save(fig,'layout')

def modes():
    f,axs=plt.subplots(4,3,figsize=(12,11.4),layout='constrained',gridspec_kw={'width_ratios':[1.62,1.18,1.]})
    for r,(name,i) in enumerate([('closed',0),('closed',1),('mixed',0),('mixed',1)]):
        dat=np.load(OUT/f'modes_{name}.npz')
        u=dat['js'][i].real;v=dat['vertices'][dat['faces']];wall=int(dat['wall'])
        order=dat['order'][i];lam=dat['lam'][order]
        a=axs[r,0]; tri=v[wall:];J=u[wall:,2].copy()
        idx=np.repeat(np.arange(12),len(J)//12)
        pts,_,w=stations(setup()[name]['g'])
        q=np.einsum('qxc,qc->qx',tri-pts[idx,None],w[idx])/.035+idx[:,None]
        p=np.stack((q,tri[:,:,2]),axis=-1)
        m=PolyCollection(p,cmap='RdBu_r',edgecolors='face',linewidths=.25,norm=Normalize(-1,1))
        m.set_array(J/np.max(abs(J)));a.add_collection(m)
        a.set(xticks=np.arange(12),xlim=(-.5,11.5),ylim=(-.18,.18),ylabel='z / λ',yticks=[-.15,0,.15])
        a.tick_params(axis='x',labelsize=8)
        for j,tt in enumerate(a.get_xticklabels()):
            if j in setup()[name]['active']:tt.set_color('#bc4b1a');tt.set_weight('bold')
        a.set_title(f"({chr(97+r)})  {NAMES[name]}    •    λₙ = {lam:+.3f}",loc='left')
        a.set_xlabel('Strip index   ·   signed $J_z$ at face centers',fontsize=9)
        a=axs[r,1]
        ok=np.all(np.isclose(v[:wall,:,0],DIMS[0]/2),axis=1)
        yz=v[:wall][ok,:,1:];J=u[:wall][ok,1:]
        m=PolyCollection(yz,cmap='RdBu_r',edgecolors='#b3bdc4',linewidths=.25,norm=Normalize(-1,1))
        m.set_array(J[:,1]/np.max(abs(J[:,1])));a.add_collection(m)
        q=yz.mean(axis=1);h=J/np.max(la.norm(J,axis=1))
        a.quiver(*q[::2].T,*h[::2].T,angles='xy',scale_units='xy',scale=15,width=.006,pivot='mid',color='#152136')
        a.set(xlim=(-.33,.33),ylim=(-.28,.28),xticks=[-.3,0,.3],yticks=[-.2,0,.2],aspect='equal',xlabel='y / λ',ylabel='z / λ')
        if not r:a.set_title('Wall at +x   ·   $J_z$ and $\\mathbf{J}_s$')
        a=axs[r,2]
        mag=la.norm(dat['field'][:,:,:,i],axis=2)
        q=a.imshow(mag/mag.max(),extent=(-.12,.12,-.12,.12),origin='lower',vmin=0,vmax=1,cmap='magma')
        a.set(xticks=[-.1,0,.1],yticks=[-.1,0,.1],xlabel='x / λ',ylabel='y / λ')
        if not r:a.set_title('ROI   ·   |E| at z = 0')
    f.colorbar(m,ax=axs[:,:2],orientation='horizontal',aspect=60,shrink=.77,pad=.018,label='Signed current / panel peak')
    f.colorbar(q,ax=axs[:,2],orientation='horizontal',pad=.018,label='Field / panel peak')
    save(f,'modes')

def evidence():
    fig,axs=plt.subplots(2,2,figsize=(11.5,7.2),layout='constrained')
    data=[r for r in read('scores.csv') if r['method']=='main']
    data.extend([dict(d,arm='cal',target_rms=10**(float(d['power'])/20)) for d in read('cal_scores.csv')])
    for ax,k,title,y_label in zip(axs.flat,['target_rms','rel','held_rel','IoU'],
        ['(a)  Target echo after blank subtraction','(b)  Material recovery','(c)  Unseen 8-port block','(d)  Support overlap'],
        ['Upper-triangle RMS (dB)','Relative $L^2$ error','Relative target-wave error','IoU at χ ≥ 0.30']):
        for name in ('closed','mixed','cal'):
            vals=np.array([float(r[k]) for r in data if r['arm']==name])
            if k=='target_rms':vals=20*np.log10(vals)
            ax.plot(np.arange(1,7),vals,marker={'cal':'^','closed':'o','mixed':'s'}[name],ms=6,color=COL[name],lw=1.5,label=NAMES[name])
        axisstyle(ax);ax.set_xticks(range(1,7));ax.set(xlabel='Independent object',ylabel=y_label,xlim=(.75,6.25))
        ax.set_title(title,loc='left')
        if k=='held_rel':ax.set_yscale('log')
    axs[0,0].legend(fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.18))
    save(fig,'paired')
def slices():
    a=np.load(OUT/'parents.npz')
    arrs=[a['fine'],*[np.load(OUT/(s+'_pred.npz'))['x'].reshape(6,5,5,5) for s in ['closed_main','mixed_main','cal','tight_main','tight_pt_cal']]]
    titles=['Reference','Original','Staggered','Ball-matched','No walls','Point, calibrated']
    with PdfPages(FIG/'objects.pdf') as pdf:
        for i,name in enumerate(a['names']):
            f,axs=plt.subplots(3,6,figsize=(13,6.9),layout='constrained')
            for j,arr in enumerate(arrs):
                x=arr[i]
                for k,dim in enumerate([2,1,0]):
                    ax=axs[k,j]
                    im=ax.imshow(np.take(x,x.shape[0]//2,axis=dim).T,cmap='viridis',vmin=0,vmax=3.2,origin='lower',extent=(-.12,.12,-.12,.12))
                    ax.set_xticks([]);ax.set_yticks([]);ax.spines[:].set_visible(False)
                    if k==0:ax.set_title(titles[j],fontsize=10)
                    if j==0:ax.set_ylabel(['XY','XZ','YZ'][k],size=11,weight='bold')
                    if k==2:ax.set_xlabel('V / Vref = %.2f'%geometry(x,a['fine'][i])['volume'],fontsize=9)
            f.suptitle('Object %02d    /    %s'%(i+1,str(name).replace('_',' ')),size=13,weight='bold')
            f.colorbar(im,ax=axs,orientation='horizontal',shrink=.56,pad=.035,aspect=55,label='Real contrast χ   ·   central planes, 0.24 λ field of view')
            pdf.savefig(f,bbox_inches='tight')
            f.savefig(FIG/f'object_{i+1:02d}.png',bbox_inches='tight')
            plt.close(f)
def ports():
    f,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,name,tag,label in zip(axs,['tight']*3,['main','pt','pt_cal'],['(a)  Finite-strip VSIE','(b)  Isolated-moment point','(c)  Blank-calibrated point']):
        m=model(name,tag);d=setup()[name];tune=d['tune']
        x=resample(np.load(OUT/'parents.npz')['fine'][0],5)
        z=material(*m,x.ravel())[0];v=abs(all_s(z,tune)-all_s(m[0],tune))
        im=ax.imshow(20*np.log10(np.maximum(v,1e-9)),vmin=-90,vmax=-24,cmap='magma')
        ax.set(xticks=[0,3,6,9,11],yticks=[0,3,6,9,11],xlabel='Transmit port',ylabel='Receive port')
        ax.set_title(label,loc='left')
    f.colorbar(im,ax=axs,shrink=.77,label='|ΔS| (dB)')
    save(f,'point')
if __name__=='__main__':layout();modes();evidence();slices();ports()
