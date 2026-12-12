"""Orthogonal material cuts, matched-field diagnostics and a paired error atlas."""
from core import *
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize, LinearSegmentedColormap

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.titlesize':10.5,
                     'axes.titleweight':'bold','axes.labelsize':9.5,'pdf.fonttype':42,
                     'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#9eabb7','axes.labelcolor':'#152a3c',
                     'text.color':'#152a3c','xtick.color':'#344d5c','ytick.color':'#344d5c'})
INK='#173348'
TEAL='#007b70'
ORANGE='#b64118'
ARM_NAMES={'random':'Random','empty':'Empty D','cl':'CL-APM','oracle':'Oracle D','empty_pad':'Empty D · idle'}
OBJECTS=('Ellipsoid','Offset spheres','Eccentric shell','Crossed bars','Graded capsule','Three lobes')
COLORS={'cl':TEAL,'empty':'#405879','random':'#768b9b','empty_pad':'#3c83bb','oracle':'#7547a2'}
CM=LinearSegmentedColormap.from_list('div',['#1a5591','#72b4ce','#fafaf4','#f5ae60','#a23816'])


def load_table(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def image(ax, data, cmap, norm):
    im=ax.imshow(data.T,origin='lower',interpolation='nearest',cmap=cmap,norm=norm)
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    return im


def save(fig,out):
    fig.savefig(out.with_suffix('.png'),dpi=195,bbox_inches='tight',pad_inches=.10,facecolor='white')
    fig.savefig(out.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.10,facecolor='white')
    plt.close(fig)


def cuts(work,output,scores,target='pmpc09_3d_03',snr=70):
    truth=read(work/'scoring.npz')['truth'][int(target[-2:])-1]
    variants=['truth','random','empty','empty_pad','cl','oracle']
    pairs={(r['target'],int(r['snr']),int(r['k']),int(r['budget_s']),r['arm']):r for r in scores}
    fig=plt.figure(figsize=(10.0,6.7))
    grid=fig.add_gridspec(4,6,left=.100,right=.97,top=.824,bottom=.070,hspace=.09,wspace=.070,
                         height_ratios=[1,1,1,.67])
    fig.text(.026,.964,'Eccentric shell in the closed PEC cavity',fontsize=15.5,weight='bold')
    fig.text(.026,.921,f'{snr} dB    /    24 codes    /    12 s per acquisition    /    6³ inversion grid    /    identical color scale',fontsize=10.4)
    norm=Normalize(0,4)
    for j,arm in enumerate(variants):
        if arm=='truth':
            material=truth
            label='Reference'
            color=INK
        else:
            material=read(work/'predictions'/(key(target,snr,24,12,arm)+'.npz'))['x'].reshape(6,6,6)
            label=ARM_NAMES[arm]
            color=COLORS[arm]
        for i,(u,v) in enumerate(((2,'xy'),(1,'xz'),(0,'yz'))):
            ax=fig.add_subplot(grid[i,j])
            im=image(ax,np.take(material,3,axis=u),'magma',norm)
            if j==0:ax.set_ylabel(v,rotation=0,labelpad=15,va='center',size=11,weight='bold')
            if i==0:ax.set_title(label,color=color,pad=7)
        ax=fig.add_subplot(grid[3,j])
        ax.axis('off')
        if arm=='truth':
            lines=('Relative L2','IoU at 0.30','Volume ratio','H1 / H2')
        else:
            row=pairs[(target,snr,24,12,arm)]
            lines=(f"{float(row['rel_l2']):.3f}",f"{float(row['iou_30']):.3f}",
                   f"{float(row['volume_ratio_30']):.2f}",
                   f"{float(row['h1_noisy_contrast_relative']):.3f} / {float(row['h2_noisy_contrast_relative']):.3f}")
        for m,label in enumerate(lines):ax.text(.5,.84-m*.24,label,ha='center',va='center',color=color,weight='bold' if arm=='cl' else 'normal')
    cb=fig.colorbar(im,cax=fig.add_axes([.730,.962,.24,.015]),orientation='horizontal',ticks=[0,1,2,3,4])
    cb.ax.tick_params(labelsize=8.2,pad=2,length=2)
    fig.text(.71,.962,'χ',ha='right',va='center',fontsize=12)
    fig.text(.027,.012,'All slices at index 3 (zero-based). H1 and H2 use noisy target-minus-blank denominators. Idle matches the CL dwell.',fontsize=9.1)
    save(fig,output/'slices')


def fields(work,output,target='pmpc09_3d_03',snr=70):
    allmaps=read((work if output.resolve()==HERE else output)/'field_maps.npz')
    metrics=load_table(output/'field_metrics.csv')
    stack=[]
    for prefix in (8,20):
        for chart in ('estimated','true'):
            tag=f'{target}__s{snr}__n{prefix}__{chart}__'
            vals={k.replace(tag,''):v for k,v in allmaps.items() if k.startswith(tag)}
            row=next(r for r in metrics if r['target']==target and int(r['snr'])==snr and int(r['prefix'])==prefix and r['chart']==chart)
            # Compare absolute mean intensity for each voxel at equal incident power.
            E0=vals['power_empty'];E1=vals['power_cl']
            v0,v1=vals['var_drop_empty'],vals['var_drop_cl']
            delta=100*(v1-v0)/vals['variance']
            stack.append((prefix,chart,vals['x'],E0,E1,100*(E1-E0)/E0,delta,row))
    vmax=max(s[j][:,:,3].max() for j in (3,4) for s in stack)
    dmax=max(abs(s[5][:,:,3]).max() for s in stack)
    pmax=max(abs(s[6][:,:,3]).max() for s in stack)
    fig=plt.figure(figsize=(10.3,8.38))
    grid=fig.add_gridspec(4,5,left=.142,right=.961,bottom=.155,top=.862,wspace=.115,hspace=.11)
    fig.text(.035,.956,'Where the next four codes put the field',fontsize=16,weight='bold')
    fig.text(.035,.919,'Eccentric shell    /    70 dB    /    same observed prefix and dwell    /    axial slice at index 3',fontsize=10.6)
    headings=['Anchor χ','Empty D  |E|²','CL-APM  |E|²','Field change (%)','Variance gain (pp)']
    scales=[Normalize(0,4),Normalize(0,vmax),Normalize(0,vmax),TwoSlopeNorm(0,-dmax,dmax),TwoSlopeNorm(0,-pmax,pmax)]
    colors=['magma','viridis','viridis',CM,CM]
    for i,(prefix,chart,x,E0,E1,d,drop,row) in enumerate(stack):
        for j,array in enumerate((x,E0,E1,d,drop)):
            ax=fig.add_subplot(grid[i,j])
            im=image(ax,array[:,:,3],colors[j],scales[j])
            if i==0:ax.set_title(headings[j],pad=8)
            if j==0:
                a='Estimate' if chart=='estimated' else 'True χ'
                ax.text(-.10,.68,f'{prefix} → {prefix+4}',transform=ax.transAxes,ha='right',fontsize=10.5,weight='bold')
                ax.text(-.10,.48,a,transform=ax.transAxes,ha='right',fontsize=10.3,color=TEAL if chart=='estimated' else INK)
                ax.text(-.10,.27,f"ΔD {float(row['gain_cl'])-float(row['gain_empty']):+.2f}",transform=ax.transAxes,ha='right',fontsize=9.4)
            if i==3:
                box=ax.get_position()
                if j==0: ticks=[0,2,4]
                elif j<=2: ticks=[0,vmax/2,vmax]
                else: ticks=[-scales[j].vmax,0,scales[j].vmax]
                cb=fig.colorbar(im,cax=fig.add_axes([box.x0,.132,box.width,.012]),orientation='horizontal',ticks=ticks)
                cb.ax.set_xticklabels([f'{t:.0f}' if abs(t)>=100 else f'{t:.2g}' for t in ticks])
                cb.ax.tick_params(length=2,pad=2,labelsize=8.2)
    fig.text(.035,.064,'Field change is relative to empty D. Variance gain compares the two reductions in local variance, relative to the same starting value.',fontsize=9.3)
    fig.text(.035,.036,'ΔD compares batch log-determinant gains. The true material is used only for diagnosis. The two field columns share one scale.',fontsize=9.3)
    save(fig,output/'fields')


def deltas(output,scores):
    rows=[r for r in scores if r['arm'] in ['cl','empty'] and int(r['budget_s']) in (6,8,12)]
    keys={(r['target'],int(r['snr']),r['arm'],int(r['k']),int(r['budget_s'])):r for r in rows}
    variants=[(24,12),(16,8),(12,6)]
    columns=('rel_l2','iou_30','h1_noisy_contrast_relative','h2_noisy_contrast_relative')
    labels=('Material error (%)','IoU loss (pp)','H1 error (%)','H2 error (%)')
    mats=np.zeros((4,6,6))
    late=np.zeros((6,6),dtype=bool)
    for i in range(6):
        target=f'pmpc09_3d_{i+1:02}'
        for j,(k,t) in enumerate(variants):
            for z,snr in enumerate((70,80)):
                a=keys[target,snr,'cl',k,t]
                b=keys[target,snr,'empty',24,12]
                late[i,2*j+z]=(a['acquisition_ok']!='True')
                for idx,col in enumerate(columns):
                    y=float(a[col]);ref=float(b[col])
                    mats[idx,i,2*j+z]=100*((ref-y) if idx==1 else (y/ref-1))
    fig=plt.figure(figsize=(12.4,4.55))
    grid=fig.add_gridspec(1,4,left=.112,right=.983,bottom=.176,top=.745,wspace=.093)
    fig.text(.018,.937,'Closed loop against 24-code empty D at 12 s',fontsize=16,weight='bold')
    fig.text(.018,.87,'Every column pair shows 70 and 80 dB. Blue indicates an improvement. Orange indicates a loss.',fontsize=10.3)
    for q,(x,title) in enumerate(zip(mats,labels)):
        ax=fig.add_subplot(grid[0,q])
        ax.imshow(x,cmap=CM,norm=TwoSlopeNorm(0,-20,20),interpolation='nearest',aspect='auto')
        ax.set_yticks(range(6),OBJECTS if q==0 else ['']*6)
        ax.set_xticks(range(6),['70','80']*3)
        ax.tick_params(length=0,pad=5,labelsize=9.2)
        for s in ax.spines.values():s.set_visible(False)
        ax.set_title(title,pad=9)
        for u in (1.5,3.5):ax.axvline(u,color='white',lw=2.5)
        for i in range(6):
            for j in range(6):
                value=x[i,j]
                label=f'{value:+.0f}' if abs(value)>=10 else f'{value:+.1f}'
                if late[i,j]:label+='*'
                ax.text(j,i,label,ha='center',va='center',size=8.1,color='white' if value<-13 or value>15 else INK)
        for j,(k,t) in enumerate(variants):ax.text((j+.5)/3,-.175,f'K{k} · {t}s',transform=ax.transAxes,ha='center',fontsize=9.0,weight='bold')
    fig.text(.018,.019,'Material and noisy held-wave errors are relative changes. IoU loss uses percentage points. Color clips at ±20.'+('  * Decision window exceeded.' if late.any() else ''),fontsize=9.3)
    save(fig,output/'paired')


if __name__=='__main__':
    work=WORK if len(sys.argv)==1 else Path(sys.argv[1])
    output=HERE if len(sys.argv)<3 else Path(sys.argv[2])
    assert json.loads((work/'seal.json').read_text())['n']==300
    rows=load_table(output/'objects.csv')+load_table(output/'empty_pad.csv')
    cuts(work,output,rows)
    fields(work,output)
    deltas(output,rows)
