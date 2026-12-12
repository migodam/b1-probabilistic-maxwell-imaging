"""Report figures use the same native cells, cuts and contrast scale within every plate."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from settings import TARGETS,SOURCE,HERE,RUN,EV,stem
from io_utils import read,save,up
from compare import panels,H1,H2
from pathlib import Path

FIG=HERE/'figures'
NAMES=['Four Cubes','Eccentric Core–Shell','Hollow Cube','Two Cubes','Crossed Bars','Graded Shell']
SHORT=['Four cubes','Core–shell','Hollow cube','Two cubes','Crossed bars','Graded shell']
CAV=['Ellipsoid','Two spheres','Core–shell','Crossed bars','Graded','Three lobes']
INK='#162f42'; GREEN='#006f6d'; BURNT='#b34f21'; GRAY='#476075'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':GRAY,'ytick.color':GRAY,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b0bec7','axes.titleweight':'bold','axes.titlecolor':INK,
                     'axes.titlesize':11,'pdf.fonttype':42})
def emit(fig,tag):
    fig.savefig(FIG/(tag+'.png'),dpi=180,facecolor='white',bbox_inches='tight',pad_inches=.15)
    if tag in ['paired','information','slices_hollow_cube_70','slices_eccentric_core_shell_70','slices_four_cubes_70']:
        fig.savefig(FIG/(tag+'.pdf'),bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
def selection(rows):
    return {(r['target'],r['snr'],r['arm'],r['k'],r['budget_s']):r for r in rows}
def volume(x):
    n=len(x)
    z=np.arange(126)
    v,h=np.meshgrid((z-62.5)/80,(z-62.5)/80,indexing='ij')
    rgb=np.zeros(v.shape+(3,));r=np.ones(v.shape)
    for t in np.linspace(.87,-.87,86):
        y=.88*t-.475*v
        pts=np.stack((.815*y-.58*h,.58*y+.815*h,.475*t+.88*v),-1)
        idx=np.floor(n*(.5+pts)).astype(int)
        visible=np.all((idx>=0)&(idx<n),axis=-1)
        sample=x[tuple(np.moveaxis(np.clip(idx,0,n-1),-1,0))]
        a=np.where(visible&(sample>=.30),.14+.33*sample/5.5,0)
        rgb+=plt.cm.magma(sample/5.5)[...,:3]*(r*a*(.99+.30*t))[...,None]
        r*=1-a
    return np.clip(rgb,0,1)
def plate(by,target,snr):
    i=TARGETS.index(target)
    xyz=[(.26,.26,.26),(.10,-.05,.061),(0,0,0),(0,0,.09),(0,0,.15),(.1,-.04,.03)][i]
    index=np.floor(12*(np.array(xyz)/1.25+.5)).astype(int)
    with np.load(SOURCE/'vault'/f'{target}.npz') as z:
        truth=z['x_fine']
    titles=['Fine truth','Random 24','Empty D 24','CL-APM 24','CL-APM 16','CL-APM 12','Oracle 24']
    plans=[('random',24),('empty',24),('cl',24),('cl',16),('cl',12),('oracle',24)]
    xs=[truth];meta=[None]
    for arm,k in plans:
        row=by[target,snr,arm,k,k*2];meta.append(row)
        with np.load(RUN/'pred'/(row['key']+'.npz')) as f:xs.append(up(f['x']))
    fig,axs=plt.subplots(4,7,figsize=(13,8))
    fig.subplots_adjust(left=.06,bottom=.18,top=.85,right=.995,wspace=.028,hspace=.06)
    fig.text(.052,.970,f'{NAMES[i]}    /    {snr} dB',size=18,weight='bold')
    coord=(index*2+.5-12)/24*1.25
    fig.text(.052,.923,'True 24³ reference and 12³ reconstructions     •     Cuts at (x, y, z) = ('+
             ', '.join(f'{s:+.3f}' for s in coord)+') λ₀     •     2 seconds per code including decisions',color=GRAY,size=11)
    for j,(x,title) in enumerate(zip(xs,titles)):
        for l,(ax,pic) in enumerate(zip(axs[:,j],[x[:,:,index[2]*2].T,x[:,index[1]*2,:].T,x[index[0]*2,:,:].T,volume(x)])):
            if l<3:im=ax.imshow(pic,cmap='magma',origin='lower',vmin=0,vmax=5.5,interpolation='nearest')
            else:ax.imshow(pic,origin='lower',interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            for s in ax.spines.values():s.set_visible(False)
            if j==0:ax.set_ylabel(['x–y','x–z','y–z','Volume'][l],labelpad=10,fontsize=11)
            if l==0:ax.set_title(title,color=GREEN if 3<=j<=5 else INK,pad=9)
            if l==3:
                text='L₂  /  IoU\nVolume ratio' if j==0 else f"{meta[j]['rel_l2']:.3f}  /  {meta[j]['iou_30']:.3f}\n{meta[j]['volume_ratio_30']:.2f} ×"
                ax.text(.5,-.08,text,transform=ax.transAxes,ha='center',va='top',fontsize=9.6)
    cb=fig.colorbar(im,cax=fig.add_axes([.145,.053,.43,.015]),orientation='horizontal',ticks=[0,1,2,3,4,5.5])
    fig.text(.054,.051,'Re χ',weight='bold')
    fig.text(.61,.05,'Volume rendering and support threshold   Re χ ≥ 0.30',color=GRAY,size=10)
    emit(fig,f'slices_{target}_{snr}')
def paired():
    rows=read(EV/'paired_individual.csv')
    fig,axs=plt.subplots(2,2,figsize=(13.2,9.1))
    fig.subplots_adjust(left=.13,right=.997,bottom=.135,top=.805,wspace=.32,hspace=.40)
    fig.text(.057,.966,'Does closed-loop sensing match 24 static codes?',size=19,weight='bold')
    fig.text(.057,.917,'Each cell shows 100 × (CL-APM error / empty D-opt error − 1).  Negative values favor CL-APM.',size=11.5,color=GRAY)
    cmap=LinearSegmentedColormap.from_list('effect',['#005653','#77bdb0','#f8faf9','#fdc797','#a13d23'])
    for i,(panel,targets,names,step) in enumerate([('open',TARGETS,SHORT,2),('cavity',sorted({r['target'] for r in rows if r['panel']=='cavity'}),CAV,.5)]):
        for j,snr in enumerate([70,80]):
            ax=axs[i,j]
            Z=np.zeros((6,9))
            for l,t in enumerate(targets):
                for m,k in enumerate((24,16,12)):
                    q,=[r for r in rows if r['panel']==panel and r['target']==t and r['snr']==snr and r['arm']=='cl'
                         and r['ref_arm']=='empty' and r['ref_k']==24 and r['k']==k and r['budget_s']==k*step]
                    for u,metric in enumerate(('rel_l2',H1,H2)):Z[l,3*m+u]=(q[metric+'_ratio']-1)*100
            im=ax.imshow(Z,aspect='auto',vmin=-25,vmax=25,cmap=cmap)
            for (a,b),v in np.ndenumerate(Z):
                txt=f'{v:+.1f}' if abs(v)<99.95 else f'{v:+.0f}'
                ax.text(b,a,txt,ha='center',va='center',size=8.45,color='white' if abs(v)>18 else INK)
            ax.set_yticks(range(6),names,fontsize=9)
            ax.set_xticks(range(9),['L₂','H1','H2']*3,fontsize=9.3)
            ax.tick_params(length=0,pad=5)
            for m,k in enumerate([24,16,12]):
                ax.text(3*m+1,-.76,f'{k} codes  ·  {k*step:g} s',ha='center',fontsize=9.6,color=GRAY)
            for m in (2.5,5.5):ax.axvline(m,c='white',lw=3)
            ax.set_title(('Open field' if i==0 else 'Closed cavity')+f'     /     {snr} dB',loc='left',pad=31,fontsize=12)
            for s in ax.spines.values():s.set_visible(False)
    bar=fig.colorbar(im,cax=fig.add_axes([.317,.06,.43,.016]),orientation='horizontal',extend='both')
    bar.set_ticks([-25,-15,-5,0,5,15,25]);bar.ax.tick_params(labelsize=9)
    fig.text(.295,.06,'Lower error',ha='right',color=GREEN);fig.text(.771,.06,'Higher error (%)',color=BURNT)
    emit(fig,'paired')

def info():
    output=[]
    fig,axs=plt.subplots(1,2,figsize=(12,5.7),sharey=False)
    fig.subplots_adjust(left=.13,right=.99,top=.72,bottom=.17,wspace=.37)
    fig.text(.046,.96,'What is gained by changing codes, and what is lost to decision time?',size=16,weight='bold')
    fig.text(.046,.90,'24 codes   /   two SNRs per material   /   log-det evaluated at projected truth after sealing',size=11,color=GRAY)
    symbols=[('code_gain','Change of codes',GREEN),('penalty','Loss of dwell',BURNT),('net','Net change',INK)]
    for ax,(panel,rows) in zip(axs,[q for q in panels() if q[0]!='long']):
        openp=panel=='open';d=selection(rows);t=48 if openp else 12
        targets=TARGETS if openp else sorted({r['target'] for r in rows})
        values=[]
        for name in targets:
            pairs=[]
            for s in (70,80):
                a=d[name,s,'cl',24,t];b=d[name,s,'empty',24,t]
                c=a['logdet_truth_static_sigma']-b['logdet_truth']
                loss=a['logdet_truth']-a['logdet_truth_static_sigma']
                net=a['logdet_truth']-b['logdet_truth']
                pairs.append([c,loss,net])
                output.append(dict(panel=panel,target=name,snr=s,code_gain=c,penalty=loss,net=net,
                        static=b['logdet_truth'],oracle=d[name,s,'oracle',24,t]['logdet_truth'],
                        D_upper=a['truth_D_upper_static_sigma'],
                        relative_noise_loss=loss/b['logdet_truth']))
            values.append(np.mean(pairs,axis=0))
        y=np.arange(6)
        for j,(_,label,c) in enumerate(symbols):
            ax.scatter(np.array(values)[:,j],y+.2*(j-1),color=c,marker=('o','s','D')[j],s=38,label=label,zorder=4)
        ax.set_yticks(y,SHORT if openp else CAV,fontsize=9.5);ax.invert_yaxis()
        ax.axvline(0,color='#92a5af',lw=1)
        for i in y:ax.axhline(i,color='#e3e7e9',zorder=0)
        ax.set_title(('Open field  ·  64 design directions' if openp else 'Closed cavity  ·  216 design directions'),loc='left',pad=12)
        ax.set_xlabel('Change in log-det relative to empty D-opt',labelpad=9);ax.tick_params(length=0)
        ax.spines['left'].set_visible(False)
    fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,loc='upper left',bbox_to_anchor=(.033,.874),ncol=3)
    save(EV/'information_budget.csv',output)
    emit(fig,'information')
if __name__=='__main__':
    FIG.mkdir(exist_ok=True)
    by=selection(read(EV/'objects.csv'))
    paired();info()
    for n in TARGETS:
        for s in [70,80]:plate(by,n,s)
