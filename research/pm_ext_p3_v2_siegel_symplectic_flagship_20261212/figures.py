"""Vector-only plots, no rasterized images. Coordinates throughout are native samples."""
from base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,LogNorm
from matplotlib.patches import Circle,Rectangle,FancyArrowPatch
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib import colors as mcolors
from itertools import product
matplotlib.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold',
 'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8.3,'legend.frameon':False,
 'xtick.direction':'out','ytick.direction':'out','axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#526674','axes.linewidth':.7,'xtick.color':'#2d4051','ytick.color':'#2d4051',
 'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','svg.fonttype':'none','pdf.fonttype':42,
 'axes.titlepad':11,'axes.labelcolor':'#192f41','text.color':'#192f41','axes.titlecolor':'#132c42'})
navy='#173b59';teal='#00766a';blue='#2476b8';red='#ba452d';gold='#bd801b';muted='#647581';purple='#7953a6'
gcolors={'orig_blank':red,'orig_pol':gold,'chord_joint':teal,'orig_joint':purple,'direct':navy,
         'exchange':blue,'chord_cross':'#8b620e','project_joint':'#91859d','chord_blank':'#71a799',
         'chord_pol':'#c27783','cayley_joint':'#5681ab','secant':'#525485'}
titles={'orig_blank':'Cayley','orig_pol':'Cayley + flips','chord_joint':'Joint','orig_joint':'Cayley + joint',
        'direct':'One-stage','exchange':'Rerouted','chord_cross':'Witness','project_joint':'Projected + joint',
        'chord_blank':'Disk','chord_pol':'Disk + flips','cayley_joint':'Fixed + joint','secant':'Secant'}
def export(fig,name,svg=True):
    for x in (['.pdf','.svg'] if svg else ['.pdf']):
        fig.savefig(F/(name+x),bbox_inches='tight',pad_inches=.07)
    plt.close(fig)
def title(ax,letter,txt):
    ax.set_title('('+letter+')  '+txt,loc='left')
def grid(ax,axis='y'):
    ax.grid(axis=axis,color='#dce5e9',linewidth=.6,zorder=-1)
    ax.set_axisbelow(True)
def subset(rows,**args):return [x for x in rows if all(str(x[k])==str(v) for k,v in args.items())]
def col(rows,k):return np.array([float(x[k]) for x in rows])
def med(rows,k):return np.median(col(rows,k))
def edge():
    data=sum([read(E/f'edge{k}.csv') for k in ('',2,3)],[])
    fig=plt.figure(figsize=(10,7.2))
    gs=fig.add_gridspec(2,2,width_ratios=[1,1.25],hspace=.54,wspace=.37)
    ax=fig.add_subplot(gs[0,0])
    ax.set_aspect('equal');ax.add_patch(Circle((0,0),1,fc='#eef6f6',ec=navy,lw=1))
    ax.plot([-1,1],[0,0],lw=.55,color='#b6c7ca')
    ax.plot([0,0],[-1,1],lw=.55,color='#b6c7ca')
    u=-.78+.55j;v=-.80-.51j
    z=(v-u)/(1-u.conjugate()*v)
    t=np.linspace(0,1,121)
    q=(z/abs(z))*np.tanh(np.arctanh(abs(z))*t)
    y=(u+q)/(1+u.conjugate()*q)
    ax.plot(y.real,y.imag,color=teal,lw=2.15);ax.scatter(y[::20].real,y[::20].imag,color=teal,edgecolor='white',s=26,zorder=4)
    ax.plot([u.real,v.real],[u.imag,v.imag],color=red,lw=1.65,ls='--')
    ax.scatter([-1],[0],marker='x',color=red,zorder=6,s=34)
    ax.text(-1.05,-.105,'−1',ha='right',color=red)
    ax.text(-.39,.37,'Geodesic',color=teal,weight='bold')
    ax.text(-.39,.17,'Equal intrinsic steps',fontsize=8,color=muted)
    ax.text(-.39,-.29,'Chord',color=red,weight='bold')
    ax.annotate('',xy=(y[32].real,y[32].imag),xytext=(-.42,.395),arrowprops=dict(color=teal,arrowstyle='-',lw=.7))
    ax.annotate('',xy=(-.79,-.22),xytext=(-.42,-.25),arrowprops=dict(color=red,arrowstyle='-',lw=.7))
    ax.set(xlim=(-1.25,1.12),ylim=(-1.05,1.05));ax.axis('off')
    title(ax,'a','One mode of the Siegel disk')
    ax=fig.add_subplot(gs[0,1])
    x=np.linspace(-2.4,2.4,101);r=np.geomspace(.005,.3,55)
    # Monotone signed log angle in degrees.
    x=np.linspace(-np.log10(181),np.log10(181),141)
    w=abs(1-(1-r[:,None])*np.exp(1j*np.sign(x)*(10**abs(x)-1)*np.pi/180))**2
    im=ax.pcolormesh(x,r,np.maximum(w,1/w),cmap='cividis',norm=LogNorm(1,4.e4),shading='nearest',edgecolors='face',linewidth=.47)
    ax.set_yscale('log')
    ax.set_yticks([.005,.02,.1,.3],['.995','.98','.90','.70'])
    angles=np.array([-180,-30,-3,0,3,30,180])
    ax.set_xticks(np.sign(angles)*np.log10(1+abs(angles)),[str(x) for x in angles])
    ax.set_xlabel('Phase from the Cayley pole (deg)');ax.set_ylabel('Singular value')
    ax.invert_yaxis();fig.colorbar(im,ax=ax,pad=.03,aspect=24,label=r'$\kappa_2(DY)$')
    title(ax,'b','Two-mode Cayley derivative')
    ax=fig.add_subplot(gs[1,0]);ax.set_yscale('log')
    sel=subset(data,family='modal',db=80,phase=0,cap=80)
    kinds=[('cayley','Cayley',red,'o'),('rtr','Disk RTR',purple,'^'),('scaled','Geodesic, scaled',teal,'s'),('project','Euclidean projection',navy,'+')]
    for l,(name,label,c,m) in enumerate(kinds):
        mdat=[col(subset(sel,r=r,method=name),'orb') for r in [.7,.9,.98,.995]]
        q=np.percentile(mdat,[25,50,75],axis=1);x=np.arange(4)+.032*(l-1.5)
        ax.plot(x,q[1],lw=1.3,marker=m,color=c,label=label,markersize=5,mfc='white',mew=1.1)
        ax.vlines(x,q[0],q[2],color=c,lw=.95)
    ax.set_ylim(1.5e-4,1.2);ax.set_xticks(range(4),['.70','.90','.98','.995'])
    ax.set_xlabel(r'Largest singular value  $\sigma_1$');ax.set_ylabel('Orbit error');grid(ax)
    title(ax,'c','Negative real axis, 80 dB')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncols=2,columnspacing=1.2,handlelength=1.6)
    ax=fig.add_subplot(gs[1,1])
    kinds=[('cayley','Cayley',red,'o'),('rtr','Disk RTR',purple,'^'),('scaled','Scaled',teal,'s'),('project','Euclidean',navy,'+')]
    for l,(name,label,c,m) in enumerate(kinds):
        for k,deg in enumerate([0,90,180]):
            a=subset(data,family='modal',r=.995,db=80,cap=80,phase=deg,method=name)
            x=3*k+.38*l
            q=np.percentile(col(a,'n'),[0,25,50,75,100])
            ax.vlines(x,q[0],q[-1],lw=.8,color=c)
            ax.vlines(x,q[1],q[3],lw=3.4,color=c)
            ax.plot(x,q[2],m,color=c,mfc='white',mew=1.25,label=label if k==0 else None)
    ax.set_xticks(np.arange(3)*3+.57,['0°','90°','180°']);ax.set_ylabel('Function evaluations')
    ax.set_xlabel('Reference rotation');ax.set_ylim(0,84);ax.set_yticks([0,20,40,60,80]);grid(ax)
    title(ax,'d','Matched rotations at 0.995')
    ax.legend(loc='center left',bbox_to_anchor=(.95,.5),frameon=True,facecolor='white',edgecolor='none')
    export(fig,'geometry')
def coverage():
    t=read(E/'cert.csv')+read(E/'relative.csv')
    labs=['Frobenius ball','Full ellipsoid','Relative SDP','Fisher SDP','Directed cuts','Fisher cuts']
    k=['ball','ellipsoid','sdp','model','cut','direction']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.2,3.65),gridspec_kw={'width_ratios':[1,1.22]})
    fig.subplots_adjust(wspace=.34)
    for j,key in enumerate(k):
        a=subset(t,kind=key)
        u,v=col(a,'issued'),col(a,'covered')
        ax.barh(j,u@v,height=.56,color=teal)
        ax.barh(j,u@(1-v),height=.56,left=u@v,color=gold)
        ax.text(u.sum()+1.8,j,str(int(u.sum())),va='center',fontsize=8.4)
    ax.set_yticks(range(6),labs);ax.invert_yaxis();ax.set_xlim(0,81);ax.set_xlabel('Online decisions issued  /  72')
    ax.set_xticks([0,18,36,54,72]);grid(ax,'x')
    ax.legend(handles=[Rectangle((0,0),1,1,color=teal,label='Covered'),Rectangle((0,0),1,1,color=gold,label='Outside set')],
              ncols=2,bbox_to_anchor=(.43,-.19),loc='upper center')
    title(ax,'a','Thresholds from five other objects')
    lab=['Four cubes','Eccentric shell','Hollow cube','Two cubes','Bars','Graded shell']
    a=subset(t,kind='cut');objs=list(dict.fromkeys(x['obj'] for x in a))
    for j,obj in enumerate(objs):
        ss=subset(a,obj=obj);x=j+np.linspace(-.21,.21,len(ss))
        sc=col(ss,'score');err=col(ss,'err');tau=float(ss[0]['tau'])
        bx.scatter(x,sc,s=17,color=navy,marker='o',label='Cut margin' if j==0 else None)
        bx.scatter(x,err,s=17,color=teal,marker='x',label='Realized error' if j==0 else None)
        bx.hlines(tau,j-.36,j+.36,color=red,lw=2.2,label='Held-out threshold' if j==0 else None)
    bx.set_ylabel('Normalized adverse direction');bx.set_xticks(range(6),['Four\ncubes','Core\nshell','Hollow\ncube','Two\ncubes','Bars','Graded\nshell'])
    bx.axhline(0,color='#b4c0c5',lw=.75)
    bx.legend(ncols=3,bbox_to_anchor=(.5,-.19),loc='upper center',columnspacing=1.1,handlelength=1.5)
    title(bx,'b','The hollow target changes the threshold');grid(bx)
    export(fig,'certificates')
if __name__=='__main__':edge();coverage()
