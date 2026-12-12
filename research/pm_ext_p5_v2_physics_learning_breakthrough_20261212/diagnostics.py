"""Paired mechanism figures. All model selection precedes the pressure analysis."""
from ports import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import importlib.util
spec=importlib.util.spec_from_file_location('cm',U/'fresnel/figures.py')
style=importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
INK,GRAY,TEAL,GOLD=style.INK,style.GRAY,style.GREEN,style.GOLD
COLD='#416e9b'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(fig,key):
    out=U/'figures';out.mkdir(exist_ok=True)
    fig.savefig(out/(key+'.png'),dpi=210,facecolor='white')
    fig.savefig(out/(key+'.pdf'),dpi=240,facecolor='white')
    plt.close(fig)
def frame(fig,topic,title,txt):
    fig.text(.055,.94,'PORT–MAXWELL    /    P5-v2        •        '+topic,weight='bold',color=TEAL,fontsize=9.8)
    fig.text(.055,.859,title,color=INK,weight='bold',fontsize=20)
    fig.text(.055,.802,txt,color=GRAY,fontsize=10)
def style_axis(a):
    a.spines[['top','right']].set_visible(False)
    a.spines[['left','bottom']].set_color('#a4b5bc')
    a.set_axisbelow(True);a.grid(axis='y',color='#d8e6ed',lw=.6)
    a.tick_params(axis='both',color='#90a8b0',labelcolor=INK,labelsize=9.3)
def stability():
    sol=read(E/'solver_pair.csv')
    samples=list(dict.fromkeys(r['sample'] for r in sol))
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.65),gridspec_kw={'width_ratios':[1.02,1]})
    fig.subplots_adjust(top=.69,bottom=.237,left=.083,right=.962,wspace=.245)
    frame(fig,'SOLVER STABILITY','Where does the numerical drift enter?',
          'Same first quadratic, two calibrated inputs. No rounding and no learned update. The residual measures distance to stationarity.')
    for ax,title in zip((a,b),('a    Absolute difference of steps','b    Sum of two normal-cone residuals')):
        style_axis(ax);ax.set_yscale('log')
        ax.set_title(title,fontsize=12,loc='left',weight='bold',color=INK,pad=13)
        ax.set_xticks(range(6),['P5 032','Polytope','Shell','Layers','Rods','Graded'])
        ax.set_ylim(2e-16,2e3);ax.set_yticks(10.**np.arange(-15,4,3))
    for i,sample in enumerate(samples):
        u,v=[r for r in sol if r['sample']==sample and (r['cap']=='60' or r['method']=='pivot')]
        for ax,k in ((a,'step_abs'),(b,'defect_sum')):
            y,z=float(u[k]),float(v[k])
            ax.plot([i,i],[y,z],lw=1.8,color='#bdd0d6')
            ax.scatter(i,y,s=40,marker='s',color=GOLD,label='L-BFGS-B, 60' if not i else None,zorder=4)
            ax.scatter(i,z,s=55,color=TEAL,label='Active set, up to 16' if not i else None,zorder=4)
        a.scatter(i,float(v['exact_bound']),marker='_',color=COLD,s=170,lw=2.3,label='Exact-solution bound' if not i else None,zorder=3)
    a.legend(loc='upper left',ncols=3,frameon=False,bbox_to_anchor=(-.08,-.159),columnspacing=1.5,fontsize=9.4)
    fig.text(.055,.048,'The shell reached the active-set cap. Two nearly identical steps can both be far from optimal.',fontsize=10,color=GRAY)
    save(fig,'solver')
def training():
    stats=read(E/'learning.csv')
    curves=read(E/'learning_curves.csv')
    cases=read(E/'learning_val.csv')
    assert len(stats)==3
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={'width_ratios':[1.,1.]})
    fig.subplots_adjust(top=.69,bottom=.222,left=.08,right=.965,wspace=.244)
    frame(fig,'DEVELOPMENT ONLY','How much does the initial proposal learn?',
        'Independent 24³ waves, 12³ labels. Training size, validation size and optimization steps increase together. The first five objects are shared.')
    for ax,title in zip([a,b],['a    Validation error before full-wave updates','b    The same five objects at selected weights']):
        style_axis(ax);ax.set_title(title,fontsize=12,loc='left',weight='bold',color=INK,pad=12)
    for i,(s,c) in enumerate(zip(stats,[GOLD,COLD,TEAL])):
        k=s['name'];label=s['train']+' train / '+s['val']+' validation'
        g=[r for r in curves if r['name']==k]
        a.plot([int(r['step']) for r in g],[float(r['val_l2']) for r in g],lw=2,label=label,color=c)
        a.scatter(int(s['best_step']),float(s['all_rel_l2']),s=32,facecolor=c,edgecolor='white',lw=.7,zorder=4)
        v=[float(r['rel_l2']) for r in cases if r['name']==k and int(r['val'])<5]
        b.bar(np.arange(5)+(i-1)*.24,v,width=.225,color=c)
    a.set(xlabel='Optimizer step',ylabel='Mean relative L2',ylim=(0,None));b.set(ylabel='Relative L2')
    b.set_xticks(range(5),['Polytope','Shell','Layers','Rods','Graded'])
    h,l=a.get_legend_handles_labels()
    fig.legend(h,l,loc='lower left',bbox_to_anchor=(.048,.065),frameon=False,ncols=3,fontsize=9.6)
    fig.text(.055,.043,'Dots mark the best validation criterion, mean relative L2 minus 0.25 times mean IoU. Validation objects influenced development.',color=GRAY,fontsize=9.7)
    save(fig,'learning')
def pressure():
    base=J/'ood/pressure'
    summary=[r for r in read(base/'summary.csv') if r['stage']=='fine']
    assert len(summary)==5
    fig,axs=plt.subplots(3,5,figsize=(12.3,9.7))
    fig.subplots_adjust(top=.804,bottom=.18,left=.083,right=.968,wspace=.044,hspace=.05)
    fig.text(.058,.962,'PORT–MAXWELL   /   P5-v2     •     OUT OF RANGE',color=TEAL,weight='bold',fontsize=10)
    fig.text(.058,.911,'What if the object exceeds the material box?',weight='bold',fontsize=20,color=INK)
    fig.text(.058,.867,'Independent stress tests at 70 dB. True nominal peak 8, reconstruction capped at 5.5. The same slice and scale are used within each column.',color=GRAY,fontsize=9.8)
    table=[]
    for i,row in enumerate(summary):
        assert int(row['idx'])==i and row['arm']=='A'
        with np.load(J/f'data/ood/{i:04d}.npz') as source, np.load(base/f'ood{i:04d}_70_A.npz') as z:
            x=source['x24'];y=z['fine_material'];x0=source['x12']
            delta=np.abs(x-y)
            # Offline localization is determined solely by high-contrast material in the independent stress label.
            j=int(np.argmax(np.maximum(x-5.5,0).sum((0,1))))
            if x.max()<=5.5:j=int(np.argmax(x.sum((0,1))))
            cone=rel(np.minimum(x,5.5),x)
            cone0=rel(np.minimum(x0,5.5),x0)
            assert float(row['l2'])+1e-8>=cone0 and float(row['fine'])+1e-8>=cone
            info=dict(family=row['family'],z=j,true_peak_24=x.max(),true_peak_12=x0.max(),above_bound_cells_24=int((x>5.5).sum()),
                      lower_rel_12=cone0,lower_rel_24=cone,rel_12=row['l2'],rel_24=row['fine'],fit=row['fit_sigma'],h1=row['h1'],h2=row['h2'],alert=row['alert'])
            table.append(info)
            for k,v in enumerate([x,y,delta]):
                ax=axs[k,i]
                im=ax.imshow(v[:,:,j].T,origin='lower',interpolation='nearest',vmin=0,vmax=8,cmap=style.CMAP)
                ax.set(xticks=[],yticks=[])
                if i==0:ax.set_ylabel(['Truth','Reconstructed','Absolute error'][k],labelpad=8,color=INK,fontsize=10.5)
                if k==0:ax.set_title(['Polytope','Shell','Layers','Rods','Graded'][i]+f'   /   z={j}',fontsize=10.2,pad=11,color=INK,weight='bold')
            pos=axs[-1,i].get_position();u=pos.x0+pos.width/2
            alarm=row['alert']=='True'
            fig.text(u,.154,('ALERT' if alarm else 'NO ALERT')+'    %.1fσ'%float(row['fit_sigma']),ha='center',color=GOLD if alarm else TEAL,fontsize=10,weight='bold')
            fig.text(u,.131,'H1  %.1fσ   H2  %.1fσ'%(float(row['h1']),float(row['h2'])),color=GRAY,fontsize=9.6,ha='center')
            fig.text(u,.109,'L2  %.3f   floor  %.3f'%(float(row['l2']),cone0),color=INK,fontsize=9.6,ha='center')
    fig.colorbar(im,cax=fig.add_axes([.091,.056,.39,.014]),orientation='horizontal')
    fig.text(.532,.057,'χ = εᵣ − 1     /     each lower bound uses the 12³ box alone',fontsize=9.7,color=GRAY)
    write_csv(E/'pressure_limits.csv',table)
    save(fig,'pressure')
if __name__=='__main__':
    for tag in sys.argv[1:] or ['stability','training','pressure']:
        {'stability':stability,'training':training,'pressure':pressure}[tag]()
