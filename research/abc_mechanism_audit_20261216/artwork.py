"""Publication figures, vector paths throughout. Panels use object-level pairing."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.lines import Line2D
from a_paths import *
from pathlib import Path
import time
F=P/'figures';F.mkdir(exist_ok=True,parents=True)
navy,teal,red,ochre='#163F6B','#0D7A67','#C44536','#C98A2C'
ink='#243D54';grey='#6B7C8F'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.4,'axes.labelcolor':ink,'text.color':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#BDCCD5','axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.titlecolor':navy,'legend.frameon':False,
                     'axes.titleweight':'bold','axes.titlesize':10.5,'axes.labelsize':9,'axes.axisbelow':True,'lines.linewidth':1.6})
def finish(fig,n):
    for ext in ('pdf','svg'):fig.savefig(F/(n+'.'+ext),facecolor='white',bbox_inches='tight',pad_inches=.14)
    plt.close(fig)
def heading(f,title,sub):
    f.text(.06,.974,title,fontsize=14.5,fontweight='bold',color=navy,va='top')
    f.text(.06,.916,sub,fontsize=9.3,va='top')
def grid(ax):ax.grid(axis='y',lw=.55,color='#D8E1E7')
def guide(c,n,l='-',marker=None):
    return Line2D([],[],color=c,label=n,ls=l,marker=marker,ms=4.2)
def c2():
    src=read(D/'C2_rates.csv')
    rr={(r['layout'],r['plane'],float(r['ghz']),float(r['scale'])):r for r in src if r['validation_noise']=='1'}
    fig,axes=plt.subplots(2,3,figsize=(10.75,6))
    fig.subplots_adjust(left=.075,right=.98,bottom=.11,top=.75,wspace=.23,hspace=.48)
    heading(fig,'Can a second reference plane reveal an aperture?','One shielded fixture  /  G3 mesh  /  1,000 replays per condition  /  independent noise on calibration and verification loads')
    fig.legend(handles=[guide(navy,'Closed wall'),guide(red,'Aperture'),guide(ochre,'Wall 99th percentile','--'),
            guide(teal,'Aperture, plane q','-','o'),guide(grey,'Aperture, plane p','--','s')],loc='center',bbox_to_anchor=(.52,.823),ncol=5,columnspacing=1.35,fontsize=8.6)
    for i,hz in enumerate([1.,2.5,4.]):
        a,b=axes[:,i];a.set_title(f'({chr(97+i)})  {hz:g} GHz   /   plane q',loc='left')
        for g,c in enumerate([navy,red]):
            v=np.sort(np.load(W.parent/'c2'/f'metrics_{i}11{g}.npz')['q'])
            a.step(v,np.arange(1,len(v)+1)/len(v),color=c,where='post')
        q=float(rr['wall','q',hz,1.]['threshold_pct'])
        a.axvline(q,c=ochre,ls='--',lw=1.3)
        a.set(xlim=(0,[.145,.395,.75][i]),ylim=(-.02,1.04),xlabel='Verification residual (%)')
        a.text((.63 if i==2 else .97),.14,f'Cutoff {q:.3f}%',color=ink,fontsize=8.0,transform=a.transAxes,ha='right',bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
        a.set_yticks([0,.25,.5,.75,1]);grid(a);grid(b)
        b.set_title(f'({chr(100+i)})  {hz:g} GHz   /   detection',loc='left')
        for p,c,m,ls in [('q',teal,'o','-'),('p',grey,'s','--')]:
            y=np.array([[float(rr['slot',p,hz,s][z])*100 for z in ('rate','lo','hi')] for s in [.5,1,2]])
            b.errorbar(np.arange(3),y[:,0],np.maximum(0,np.stack([y[:,0]-y[:,1],y[:,2]-y[:,0]])),ls=ls,c=c,marker=m,capsize=2.25,ms=4.4)
            if p=='q':
                for j,val in enumerate(y[:,0]):
                    b.text(j,val+9 if val<70 else val-14,('%g%%'%round(val,1)),ha='center',color=c,fontsize=8.5)
        b.set(xticks=[0,1,2],xticklabels=['0.5×','1×','2×'],xlabel='Receiver noise scale',xlim=(-.27,2.27),ylim=(-4,106),yticks=[0,25,50,75,100])
    axes[0,0].set_ylabel('Empirical cumulative fraction')
    axes[1,0].set_ylabel('Aperture detections (%)')
    finish(fig,'C2_detection')
colors=dict(DBIM=grey,Frozen=red,VPD=teal,Refresh=ochre,Reverse=navy)
labels=dict(DBIM='DBIM',Frozen='Fixed-12',VPD='VPD-12',Refresh='Refreeze each step',Reverse='Rev-Hop')
def trajectory():
    r=read(D/'A_steps.csv');rr=read(D/'A_refresh_steps.csv')
    fig,ax=plt.subplots(2,3,figsize=(11.25,6.55));fig.subplots_adjust(left=.073,right=.98,bottom=.101,top=.77,hspace=.37,wspace=.235)
    heading(fig,'Training trajectories and physical returns','Six materials per band  /  medians over the same objects  /  one forward includes six tones and all 16 illuminations')
    fig.legend(handles=[guide(colors[m],labels[m]) for m in MAIN+['Refresh']]+[guide(ink,'Accepted state'),guide(ink,'Best physical return','--')],
          ncol=6,columnspacing=1.13,loc='center',bbox_to_anchor=(.52,.835),fontsize=8.7)
    for j,(b,title,chosen,source) in enumerate([('II','Band II',MAIN,r),('III','Band III',MAIN,r),('II','Band II   /   paired replay',ctrl,rr)]):
        def series(m,k):
            x=[s for s in source if s['method']==m and s.get('band',b)==b]
            v=np.unique([int(s['forward']) for s in x])
            y=np.array([[float(s[k]) for s in x if int(s['forward'])==n] for n in v])
            assert y.shape[1]==6;return v,np.median(y,axis=1)
        for i in (0,1):
            a=ax[i,j];grid(a)
            for stage in range(12,66,11):a.axvline(stage,ls=':',color='#c4d0d9',lw=.65,zorder=.1)
            a.set_title(f'({chr(97+3*i+j)})  '+title,loc='left')
            for m in chosen:
                c=colors[m]
                for k,ls in enumerate(['-','--']):
                    col=([['current_fine_rel','return_fine_rel'],['raw_current','raw_return']] if j<2 else [['current_L2','return_L2'],['raw_current','raw_return']])[i][k]
                    x,y=series(m,col);a.plot(x,y,ls=ls,color=c,lw=1.55 if k else 1.35)
            a.set(xlim=(0,68),xticks=[1,12,23,34,45,56,67])
            if i:a.set_yscale('log');a.set_xlabel('Charged forward calls')
            else:a.axhline(.5,c='#A9ADB3',ls='-.',lw=.8);a.set_ylim(.32,max(1.26,a.get_ylim()[1]))
    ax[0,0].set_ylabel('Native relative $L^2$ error');ax[1,0].set_ylabel('Physical training residual')
    finish(fig,'A_trajectory')
def pairplot():
    r=read(D/'A_endpoints.csv')
    fig,ax=plt.subplots(2,3,figsize=(10.95,6.6));fig.subplots_adjust(left=.07,right=.981,bottom=.1,top=.762,hspace=.35,wspace=.225)
    heading(fig,'A positive initial slope does not guarantee recovery','Negative gradients point downhill  /  the actual accepted update includes box constraints and step scaling  /  dots in each column share one material')
    fig.legend(handles=[guide(colors[m],labels[m],'-','o') for m in MAIN+['Reverse']],ncol=4,loc='center',bbox_to_anchor=(.5,.834))
    for i,b in enumerate(BANDS):
        for j,(k,title) in enumerate([('cos_initial','Initial gradient cosine'),('cos_first_accepted','First accepted step cosine'),('fine_rel','Returned relative $L^2$')]):
            a=ax[i,j];grid(a);a.set_title(f'({chr(97+3*i+j)})  {b}   /   '+title,loc='left',fontsize=9.9)
            a.axhline(.5 if j==2 else 0,c=navy,alpha=.45,lw=.75,ls='--')
            for h,m in enumerate(MAIN+(['Reverse'] if j==2 else [])):
                v=sorted([s for s in r if s['band']==b and s['method']==m],key=lambda u:u['object'])
                z=np.array([float(u[k]) if u[k]!='NA' else np.nan for u in v])
                a.plot(np.arange(1,7)+(h-1.5)*.085,z,ls='',marker=['s','^','o','D'][h],color=colors[m],ms=5)
            a.set(xlim=(.45,6.55),xticks=range(1,7),xticklabels=[f'Y{i:02d}' for i in range(1,7)])
            if j<2:a.set_ylim(-.91,1.01)
            else:a.set_ylim(0,1.42)
    finish(fig,'A_objects')
def images():
    for n in (1,3,4):
        y=np.load(A/'data/offline'/f'Y{n:02d}.npz')['x'].reshape((16,)*3)
        xs=[y]+[np.load(A/'data/fit'/(name('II',(n-1)//3,m)+'.npz'))['x'][(n-1)%3].reshape((8,)*3) for m in MAIN]
        xs+=[np.load(W/'run'/('prefix_'+name('II',(n-1)//3,'Refresh')+'.npz'))['x'][(n-1)%3].reshape((8,)*3)]
        fig=plt.figure(figsize=(8.15,9.1));gf=fig.add_gridspec(5,4,left=.155,bottom=.086,top=.86,right=.976,hspace=.095,wspace=.09)
        cmap=mc.LinearSegmentedColormap.from_list('contrast',['#f8f9fa','#a8d7d4',teal,navy,'#41264e'])
        normal=mc.Normalize(0,12)
        heading(fig,f'Y{n:02d}    /    Band II material contrast','Central positive-side sections  /  30 mm field of view  /  support at χ ≥ 0.30')
        for row,(v,lab) in enumerate(zip(xs,['Reference','DBIM','Fixed-12','VPD-12','Refreeze'])):
            for col,dim in enumerate([2,1,0]):
                a=fig.add_subplot(gf[row,col]);m=len(v)
                # Common physical cut 0+ (all grids are even).
                a.pcolormesh(np.linspace(-15,15,m+1),np.linspace(-15,15,m+1),np.take(v,m//2,axis=dim).T,cmap=cmap,norm=normal,edgecolors='face',linewidth=.03)
                a.set(xticks=[],yticks=[],aspect='equal')
                for spine in a.spines.values():spine.set_visible(True)
                if not row:a.set_title(['XY','XZ','YZ'][col])
                if not col:a.text(-.1,.5,lab+'\n'+str(m)+'³',transform=a.transAxes,ha='right',va='center',fontsize=9.5,color=navy,weight='bold')
            a=fig.add_subplot(gf[row,3],projection='3d')
            a.voxels(v>=.30,facecolors=cmap(normal(v)),edgecolor='#5b7688',linewidth=.17,shade=False)
            a.view_init(26,-52);a.set(xlim=(0,m),ylim=(0,m),zlim=(0,m));a.set_box_aspect((1,1,1),zoom=1.06);a.set_axis_off()
            if not row:a.set_title('Volume',y=.97)
        cb=fig.colorbar(mpl.cm.ScalarMappable(norm=normal,cmap=cmap),cax=fig.add_axes([.225,.051,.645,.014]),orientation='horizontal',ticks=np.arange(0,13,2))
        cb.solids.set_rasterized(False);cb.set_label('Material contrast  χ')
        finish(fig,f'A_Y{n:02d}')
if __name__=='__main__':
    for job in sys.argv[1:] or ['trajectory','pairplot','images','c2']:
        st=time.perf_counter();globals()[job]();print(job,time.perf_counter()-st,flush=True)
