"""Vector figures at the original resolution, without interpolation."""
from scope import *
import csv
os.environ.setdefault('MPLCONFIGDIR',str(SCR/'mpl'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
mpl.rcParams.update({'svg.fonttype':'none','font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':'#22374b','axes.titlecolor':'#162d42',
                     'xtick.color':'#33495c','ytick.color':'#33495c','axes.edgecolor':'#9aabba',
                     'text.color':'#213c52','legend.frameon':False})
colors={'E':'#26384a','H':'#c35434','S':'#047d84','A':'#7358a4'}
name={'E':'Empty only','H':'Sphere · hard','S':'Sphere · soft','A':'Pilot · soft'}
def get(table,arm,e,m,k):
    return np.asarray([float(x[k]) for x in table if (x['arm'],x['env'],x['method'])==(arm,e,m)])
def mechanism():
    summary=list(csv.DictReader((DATA/'summary.csv').open()))
    samples=list(csv.DictReader((DATA/'samples.csv').open()))
    fig,axs=plt.subplots(2,3,figsize=(13,6.7))
    fig.subplots_adjust(hspace=.57,wspace=.39,top=.83,bottom=.12,left=.061,right=.976)
    fig.text(.04,.951,'How much material signal survives nuisance suppression?',fontsize=16,weight='bold')
    fig.text(.04,.91,'12 strips   /   four tones   /   120 error coordinates   /   8 paired dielectric objects, one assembly draw',fontsize=9.2)
    for i,arm in enumerate(ARMS):
        spec=np.load(DATA/f'sphere_{arm}.npz')
        a,b,c=axs[i]
        for ax in [a,b,c]:
            ax.grid(axis='y',alpha=.16)
            ax.set_axisbelow(True)
            ax.tick_params(length=2)
        for m in METHODS[:3]:
            y=spec[m]
            a.semilogy(np.arange(1,106), y[:105],c=colors[m],lw=1.8,label=m)
            r=int(np.sum(y>=1))
            a.plot(r,y[r-1],marker='o',markeredgecolor='white',markeredgewidth=.7,c=colors[m],ms=5)
        a.set_ylim(.05,2.e3)
        a.set_xlim(0,105)
        a.set_xticks([1,25,50,75,100])
        a.axhline(1,c='#8a9aa4',ls='--',lw=.9)
        a.set_title(arm+'   |   Sphere tangent',loc='left',weight='bold',fontsize=10)
        a.text(.98,.93,'r = '+' / '.join(str(np.sum(spec[m]>=1)) for m in METHODS[:3]),va='top',ha='right',transform=a.transAxes,fontsize=8.5)
        a.set_xlabel('Direction index    (E / H / S)')
        a.set_ylabel('Sensitivity  [σ]')
        b.set_title(arm+'   |   Retained wave energy',loc='left',weight='bold',fontsize=10)
        x=np.arange(3)
        kset=['signal_power','shift_power','noise_power']
        ik=['#21445d','#d39143','#a8bdbd']
        for j,k in enumerate(kset):
            vals=np.array([get(summary,arm,'tol100',m,k)[0] for m in METHODS[1:]])*100
            b.bar(x+(j-1)*.235,vals-.1,.207,bottom=.1,color=ik[j],label=['Material','Error','Noise'][j])
        b.legend(loc='upper center',ncol=3,fontsize=7.9,bbox_to_anchor=(.5,1.03),handlelength=1.,columnspacing=.95,handletextpad=.45)
        b.set_xticks(x, METHODS[1:])
        b.set_yscale('log');b.set_ylim(.1,500);b.set_yticks([.1,1,10,100],['0.1','1','10','100']);b.minorticks_off()
        b.set_xlabel('Weighting applied to raw waves')
        b.set_ylabel('Median power retained [%]')
        c.set_title(arm+'   |   Material recovery',loc='left',weight='bold',fontsize=10)
        x=np.arange(4)
        for e,ls,col,label in [('tol100','-','#a3492c','As built'),('main','--','#00757c','Nominal')]:
            curves=np.stack([get(samples,arm,e,m,'rel') for m in METHODS])
            if e=='tol100':
                c.plot(x,curves,lw=.78,c='#b96742',alpha=.3)
            c.plot(x,np.median(curves,axis=1),color=col,marker='o',ms=5.4,mec='white',mew=.65,
                   lw=1.9,ls=ls,label=label)
        c.set_xticks(x, METHODS)
        c.set_xlim(-.25,3.25)
        c.set_ylim(0,c.get_ylim()[1]*1.21)
        c.set_xlabel('Same solver, same regularization')
        c.set_ylabel('Relative L2 error')
        c.legend(loc='upper center',ncol=2,fontsize=8)
    x=.215
    for m in METHODS:
        fig.text(x,.028,m,weight='bold',color=colors[m],fontsize=10)
        fig.text(x+.017,.028,name[m],fontsize=9.5)
        x+=.16
    fig.savefig(DATA/'projection.svg')
    fig.savefig(SCR/'projection-preview.png',dpi=110)
    plt.close(fig)
def atlas(view='first'):
    path=DATA if view=='first' else DATA/'lots'
    rows=list(csv.DictReader((path/'samples.csv').open()))
    ref=np.load(d.DATA/'offline'/('confirm.npz' if view=='confirm' else 'blind.npz'))
    X=ref['x']
    if view=='first':
        title0='Eight materials in the perturbed arrays'
        right=[(a+' · '+m,a,m,'tol100') for a in ARMS for m in METHODS]
    elif view=='confirm':
        title0='S2, one new assembly per object'
        right=[(name+' · '+m,'S2',m,e) for e,name in [('ref8','Nominal'),('lot8','Assembly')] for m in ('E','S','G')]
    else:
        title0='Half tolerance and metal mesh mismatch'
        right=[(a+' '+name+' · '+m,a,m,e) for e,name in [('tol50','half'),('fine','fine')] for a in ARMS for m in ('E','S')]
    lay=[('Reference',None,None,None)]+right
    width=69+199*len(lay)
    # One common color map. Cells are 16 x 16 in the reference and 8 x 8 in estimates.
    cmap=mpl.colors.LinearSegmentedColormap.from_list('heat',['#f2f6f8','#90c8d4','#23879c','#203956','#55294b','#ca503a','#f5a850'])
    cols=[to_hex(cmap(q)) for q in np.linspace(0.,1.,256)]
    tags=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="1044" viewBox="0 0 {width} 1044">',
          '<rect width="100%" height="100%" fill="white"/>',
          '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#1c3549">']
    def label(x,y,txt,size=14,bold=False,center=False,color='#1c3549'):
        anchor='middle' if center else 'start'
        wt='700' if bold else '400'
        tags.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{wt}" fill="{color}">{txt}</text>')
    label(28,37,title0,25,True)
    label(28,65,'XY, XZ, YZ through the positive central cell. Each cell is shown at its recovered value. Captions give L2 error and support volume ratio V.',15)
    label(width-470,34,'Contrast χ',15,True)
    for j,col in enumerate(cols):
        tags.append(f'<rect x="{width-360+j}" y="20" width="1.1" height="16" fill="{col}"/>')
    for j in range(5):label(width-360+64*j,55,j,14,False,True)
    cell=60
    for col,(title,a,m,e) in enumerate(lay):
        x0=58+199*col
        label(x0+92,102,title,18,True,True,colors.get(m,'#1c3549'))
        for j in range(8):
            y0=122+j*111
            if not col:
                label(18,y0+36,f'{j+1:02d}',16,True)
                v=X[j]
                caption='16³'
            else:
                r=next(r for r in rows if (r['arm'],r['method'],r['env'],r['id'])==(a,m,e,str(ref['ids'][j])))
                v=np.load(fitpath(a,e,r.get('chosen',m),j))['x'].reshape((8,8,8))
                caption=f"{float(r['rel']):.3f}    V {float(r['volume']):.2f}"
            n=len(v);dx=cell/n
            for i,plane in enumerate((v[:,:,n//2],v[:,n//2,:],v[n//2,:,:])):
                x=x0+i*62
                for ip,row in enumerate(plane.T[::-1]):
                    for jp,value in enumerate(row):
                        fill=cols[np.clip(int(round(value*255/4)),0,255)]
                        tags.append(f'<rect x="{x+jp*dx:g}" y="{y0+ip*dx:g}" width="{dx+.04:g}" height="{dx+.04:g}" fill="{fill}"/>')
            label(x0+92,y0+80,caption,14,False,True)
    label(28,1025,'E = empty-subtracted baseline     H = sphere hard projection     S = sphere soft weighting     A = pilot soft weighting     G = residual trigger     V uses χ ≥ 0.30.',15)
    tags+=['</g>','</svg>']
    (path/('sections.svg' if view=='first' else view+'.svg')).write_text('\n'.join(tags))
if __name__=='__main__':
    mechanism();atlas()
