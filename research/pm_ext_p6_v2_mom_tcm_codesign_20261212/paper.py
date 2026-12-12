"""Vector figures for the paired endpoints, PL-TCM alignment and grid controls."""
from aggregate import *
from matplotlib import pyplot as plt, colors, ticker, patches
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib as mpl
FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
ink='#142f48';blue='#2266a6';orange='#c44d18';teal='#00867b';gray='#546879';lav='#6954a2'
PALETTE=[blue,orange,teal,lav]
def style():
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10.4,'axes.titleweight':'bold',
        'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':gray,'axes.linewidth':.72,
        'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink,
        'axes.grid':True,'grid.color':'#dce5ed','grid.linewidth':.55,'xtick.major.size':3,
        'ytick.major.size':3,'axes.axisbelow':True,'pdf.fonttype':42,'ps.fonttype':42,
        'mathtext.fontset':'dejavusans','legend.frameon':False,'savefig.facecolor':'white'})
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(FIG/(name+'.'+ext),dpi=285,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
def scatter():
    b=results('E','baseline');m=results('E','mobile')
    fig,axs=plt.subplots(2,2,figsize=(8.5,7.0),layout='constrained')
    limits=[(.49,.947),(.205,.637),(0,1.8),(0,.89)]
    labels=[r'Relative material $L^2$ error',r'Volume IoU  ($\chi\geq 0.30$)',
        r'Hidden $\Delta S$ error at 3.0 GHz (%)',r'All-port $\Delta S$ error at 3.6 GHz (%)']
    offsets=[[(1,-14),(1,-15),(1,-15),(2,-14),(3,6),(0,7)],
             [(-14,5),(2,-14),(4,4),(1,-13),(3,-15),(3,-14)],
             [(3,-14),(4,5),(-14,4),(-15,5),(3,5),(-15,-14)],
             [(3,-13),(3,-13),(2,5),(-15,-13),(2,5),(-15,-12)]]
    for j,ax in enumerate(axs.ravel()):
        scale=100 if j>1 else 1
        x=b[:,j]*scale;y=m[:,j]*scale
        a,z=limits[j]
        ax.fill_between([a,z],[a,z],z if j==1 else a,facecolor='#e8f5f1',zorder=-3)
        ax.plot([a,z],[a,z],lw=1,ls=(0,(3,2)),color=gray)
        for i,(u,v) in enumerate(zip(x,y)):
            ax.scatter([u],[v],color=orange if j==3 and i==0 else teal,s=43,edgecolors='white',linewidth=.7,zorder=3)
            ax.annotate('%02d'%(i+1),(u,v),xytext=offsets[j][i],textcoords='offset points',
                        fontsize=8,color=ink,weight='semibold')
        ax.set_xlim(a,z);ax.set_ylim(a,z)
        ax.set_xlabel('Fixed array');ax.set_ylabel('Mobile array')
        ax.set_title('('+chr(97+j)+')  '+labels[j],loc='left',pad=8)
        for p in [ax.xaxis,ax.yaxis]:p.set_major_locator(ticker.MaxNLocator(nbins=5))
        ax.text(.045 if j!=1 else .95,.93 if j!=1 else .08,'6 / 6',weight='bold',color=teal,
                transform=ax.transAxes,va='top' if j!=1 else 'bottom',ha='left' if j!=1 else 'right',fontsize=11)
    save(fig,'paired')
def phase_parts(c):
    allA=[]
    for m,f in zip(load(c,5,c['fs']),c['fs']):
        z,e=material(m,ball(5))
        _,J,_,H=deriv(z,e,m[-1],loads(c,f),f)
        allA.append(J)
        if f==3.:
            mb=get(view(c,f),f,'main',6);Z=mb[0];d=[material(mb,ball(6))[0]-Z]
            norm=la.norm(unobs(matched(Z+d[-1],f)[0]-matched(Z,f)[0]))
            hidden_op=real(H)/norm
    A=real(np.vstack(allA))/(SIG*np.sqrt(len(allA)))
    _,s,V=la.svd(A,full_matrices=False)
    return s,la.norm(hidden_op@V.T,axis=0)
def phase():
    thresholds=np.geomspace(.04,35.,340)
    size=np.geomspace(.006,.8,190)
    out={};tab=[]
    for b,arm in [('B','baseline'),('B','fin'),('E','baseline'),('E','mobile'),('E','combined'),('E','original')]:
        s,g=phase_parts(read(b)[arm])
        v=s[None,:]*.1*np.sqrt(125)>=thresholds[:,None]
        tr=(v@(g/np.maximum(s,1e-12))**2)
        tail=(~v)@(g*g)
        out[b+'_'+arm]=tr[None,:]+size[:,None]**2*tail[None,:]
        r=s*.1*np.sqrt(125)>=1
        tab.append(dict(band=b,arm=arm,rank=r.sum(),weak=la.norm(g[~r])/la.norm(g),T=la.norm(g[r]/s[r]),
                    weak_gain=la.norm(g[~r]),totalH=la.norm(g),expected=np.hypot(la.norm(g[r]/s[r]),.1*la.norm(g[~r]))))
    np.savez_compressed(DATA/'phase.npz',**out,threshold=thresholds,size=size)
    table(DATA/'phase.csv',tab)
    fig=plt.figure(figsize=(9.1,6.1),layout='constrained')
    gs=fig.add_gridspec(2,3,width_ratios=[1,1,.046],height_ratios=[1.15,1])
    cm=colors.LinearSegmentedColormap.from_list('phase',['#ae3c1c','#f2b48e','#fcfbf7','#7bc9bc','#006b69'])
    for i,(b,a,label) in enumerate([('B','fin','Three tones, fixed tilt'),('E','mobile','Four tones, mobile')]):
        ax=fig.add_subplot(gs[0,i]);ax.grid(False)
        d=10*np.log10(out[b+'_baseline']/out[b+'_'+a])
        q=ax.pcolormesh(thresholds,size,d,shading='auto',vmin=-8,vmax=8,cmap=cm,rasterized=True)
        if np.min(d)<0<np.max(d):ax.contour(thresholds,size,d,levels=[0],colors=[ink],linewidths=.60)
        ax.set_xscale('log');ax.set_yscale('log')
        ax.scatter([1],[.1],marker='*',s=170,c='#ffcf4d',edgecolors=ink,zorder=4,linewidth=.8)
        ax.set_title('('+chr(97+i)+')  '+label,loc='left',pad=7)
        ax.set_xlabel('Whitened singular-value threshold')
        ax.set_ylabel('Weak-direction standard deviation')
    bar=fig.colorbar(q,cax=fig.add_subplot(gs[0,2]),extend='both')
    bar.set_label('Predicted hidden-error reduction (dB)')
    data=rows(DATA/'transfer.csv')
    for j,v in enumerate(['H3','out']):
        ax=fig.add_subplot(gs[1,j])
        for i,k in enumerate(ARMS):
            sel=[x for x in data if x['arm']==k and x['observable']==v]
            y=100*np.array([[float(x[t]) for t in ['grid','active','weak','actual']] for x in sel])
            X=np.arange(4)+(i-1.5)*.193
            ax.vlines(X,y.min(0),y.max(0),color=PALETTE[i],alpha=.72,lw=.85)
            ax.scatter(X,np.median(y,axis=0),color=PALETTE[i],s=24,marker='os^D'[i],label=['Fixed','Mobile','Retuned','Rotated'][i],zorder=4)
        ax.set_yscale('log');ax.set_xticks(np.arange(4),['Grid*','Active','Weak','Total'])
        ax.set_ylabel('Relative wave amplitude (%)')
        ax.set_title('('+chr(99+j)+')  '+['Hidden, 3.0 GHz','All ports, 3.6 GHz'][j],loc='left',pad=8)
        if j==1:ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(-.13,-.12),columnspacing=2.5)
    save(fig,'alignment')
def slices():
    t=np.load(ROOT/'kernel/data/parents.npz')
    names=['Oblique ellipsoid','Unequal spheres','Eccentric shell','Crossed bars','Graded capsule','Three lobes']
    cases=[]
    for key in ['baseline','original','mobile','combined']:
        a=ident('E',key,6)
        cases.append(np.load(a/'n5_r1_l150_main.npz')['x'].reshape(6,5,5,5))
    colorscale=mpl.colormaps['magma']
    with PdfPages(FIG/'volumes.pdf') as pdf:
        for i in range(6):
            fig,axs=plt.subplots(5,4,figsize=(7.8,8.8),layout='constrained')
            for a,col in zip(axs[0],['XY   /   z = 0⁺','XZ   /   y = 0⁺','YZ   /   x = 0⁺','Maximum over z']):
                a.set_title(col,fontsize=9)
            for j,(name,v) in enumerate(zip(['Reference  12³','Fixed  5³','Retuned  5³','Mobile  5³','Rotated  5³'],[t['fine'][i]]+[x[i] for x in cases])):
                m=len(v)//2
                for ax,x in zip(axs[j],[v[:,:,m],v[:,m,:],v[m,:,:],v.max(axis=2)]):
                    ax.grid(False);ax.set_xticks([]);ax.set_yticks([])
                    q=ax.imshow(x.T,origin='lower',cmap=colorscale,vmin=0,vmax=3.2,interpolation='none')
                axs[j,0].set_ylabel(name,fontsize=9)
            fig.colorbar(q,ax=axs.ravel().tolist(),label=r'Material contrast $\chi$',shrink=.64,aspect=35)
            fig.suptitle(f'{i+1:02d}    {names[i]}',weight='bold',fontsize=12)
            pdf.savefig(fig,bbox_inches='tight')
            if i in [0,3]:fig.savefig(FIG/f'volume_{i+1}.png',dpi=200,bbox_inches='tight')
            plt.close(fig)
if __name__=='__main__':
    style();scatter();phase();slices()
