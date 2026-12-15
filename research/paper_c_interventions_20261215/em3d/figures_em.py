"""Vector figures. Field sections are actual line-integral solutions, no interpolation."""
from common_em import *
os.environ.setdefault('MPLCONFIGDIR',str(RUN/'mpl'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,NullLocator
from check_fields import rectangular
from acquire_em import field_path
from yee import Yee
import argparse

INK='#122a41';MUTE='#4c6171';GRID='#d4dde4'
COL=('#234b75','#cd681b','#088469','#9b3868')
MARK=('o','s','^','D')
LAB=('Sealed','Aperture','Shifted','Split pads')
GNAMES={'coarse':'G1','fine':'G2','vertical':'G3'}
mpl.rcParams.update({'font.size':8.2,'font.family':'DejaVu Sans','text.color':INK,
 'axes.labelcolor':INK,'axes.edgecolor':MUTE,'axes.linewidth':.6,'xtick.color':MUTE,'ytick.color':MUTE,
 'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,
 'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
 'legend.fontsize':7.5,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none',
 'axes.unicode_minus':True,'mathtext.fontset':'dejavusans'})


def output(fig,name,preview):
    for suffix in ('pdf','svg'):
        fig.savefig(TABLES/(name+'.'+suffix),facecolor='white')
    if preview:fig.savefig(RUN/(name+'.png'),dpi=180,facecolor='white')
    plt.close(fig)


def panel(fig,x,y,letter,title):
    fig.text(x,y,letter,color=COL[0],weight='bold',fontsize=10,va='baseline')
    fig.text(x+.029,y,title,color=INK,weight='bold',fontsize=8.8,va='baseline')


def isolate(g,b):
    mesh=Yee(g,b);nx,ny,nz=mesh.dims;h=mesh.h
    with np.load(field_path(g,4.,b,'isolation')) as packet:
        voltage=rectangular(packet['E'],mesh.edges[2][:,round(4./h[1]),:])[:,:,0]
    field=abs(voltage)/(.001*h[2])
    return np.r_[0,(np.arange(nx)+.5)*h[0],24],np.linspace(0,4,nz+1),field.T


def sections(g,data,preview):
    fig=plt.figure(figsize=(7.16,4.10))
    panel(fig,.023,.939,'A','Coupled strips and contact planes')
    ax=fig.add_axes([.076,.580,.39,.302])
    ax.add_patch(Rectangle((0,0),24,12,facecolor='#f2f6f7',edgecolor=INK,lw=.95))
    for y in (4,8):
        for lo in (2,13):
            ax.add_patch(Rectangle((lo,y-1),9,2,facecolor='#e7b680',edgecolor='#9c6630',lw=.65))
        for x,n in ((2,'a'),(10,'p'),(13,'q'),(21,'t')):
            ax.add_patch(Rectangle((x,y-1),1,2,facecolor=COL[0],ec=INK,lw=.45))
            if y==8:ax.text(x+.5,9.33,n,ha='center',va='bottom',weight='bold',fontsize=8.5)
        ax.plot([11,13],[y,y],lw=1.2,color=COL[2],dashes=(1.4,.8))
    for yy in ((0,2),(10,12)):ax.plot([12,12],yy,color=INK,lw=2.2)
    ax.plot([12,12],[2,10],color=COL[1],lw=1,dashes=(2,1.4))
    for xpos,col in ((8,COL[2]),(6,COL[3])):
        for y in (4,8):ax.add_patch(Rectangle((xpos,y-1),1,2,fc='white',ec=col,lw=1))
    ax.text(5.9,1.33,'Feed',ha='center',va='center',color=MUTE,fontsize=7.5)
    ax.text(18,1.33,'Terminated pair',ha='center',va='center',color=MUTE,fontsize=7.5)
    ax.set(xticks=[0,6,12,18,24],yticks=[0,4,8,12],xlim=(0,24),ylim=(0,12))
    ax.set_ylabel('y (mm)',labelpad=1.2);ax.set_xlabel('x (mm)',labelpad=1)
    panel(fig,.528,.939,'B','Transfer with both series arms removed')
    ax=fig.add_axes([.601,.580,.365,.302])
    for j,grid in enumerate(PRIMARY):
        rows=[r for r in data if r['layout']=='slot' and r['grid']==grid]
        if not rows:continue
        rows.sort(key=lambda r:float(r['frequency_ghz']))
        ax.plot([float(r['frequency_ghz']) for r in rows],[float(r['leak_max_db']) for r in rows],
           lw=1.15,color=COL[j],marker=MARK[j],ms=5.3-0.6*j,mew=.95,
           mfc='white' if j!=2 else COL[j],ls=('-','--',':')[j],label=GNAMES[grid])
    ax.set(xticks=FREQ,xlim=(.87,4.13),ylim=(-66,-40),yticks=[-65,-60,-55,-50,-45,-40])
    ax.set_xlabel('Frequency (GHz)',labelpad=1)
    ax.set_ylabel(r'$\max\,|S_{q\leftarrow a}|$ (dB)',labelpad=.8)
    ax.grid(axis='y',lw=.55,color=GRID);ax.set_axisbelow(True)
    ax.legend(loc='upper left',handlelength=1.8,borderaxespad=.2,labelspacing=.22)
    panel(fig,.023,.430,'C','Sealed partition')
    panel(fig,.528,.430,'D','Open aperture')
    allsecs=[isolate(g,b) for b in ('wall','slot')]
    maximum=max(np.max(item[-1]) for item in allsecs)
    for j,((x,z,E),offset) in enumerate(zip(allsecs,(.076,.57))):
        ax=fig.add_axes([offset,.221,.391,.171])
        P=20*np.log10(np.maximum(E/maximum,1.e-4))
        pc=ax.pcolormesh(x,z,P,cmap='magma',vmin=-80,vmax=0,edgecolors='face',linewidth=.09,shading='flat')
        for lo in (2,13):ax.plot([lo,lo+9],[1,1],lw=1.25,c='#b5efff',solid_capstyle='butt')
        ax.plot([12,12],[0 if j==0 else 3,4],lw=1.2,c='#b5efff',solid_capstyle='butt')
        ax.set(xlim=(0,24),ylim=(0,4),xticks=[0,6,12,18,24],yticks=[0,1,2,3,4])
        ax.set_xlabel('x (mm)',labelpad=.4)
        ax.set_ylabel('z (mm)',labelpad=1.2)
    cb=fig.colorbar(pc,cax=fig.add_axes([.158,.083,.687,.021]),orientation='horizontal',ticks=[-80,-60,-40,-20,0])
    cb.solids.set_rasterized(False)
    cb.ax.tick_params(length=2,pad=1.5)
    cb.set_label(r'$|E_z|$ relative to the joint maximum (dB)  ·  '+GNAMES[g]+'  ·  4 GHz  ·  y = 4 mm',labelpad=.4)
    output(fig,'field_sections',preview)


def diagnostics(g,data,preview):
    fig=plt.figure(figsize=(7.16,4.53))
    chosen=[r for r in data if r['grid']==g]
    panels=[('A','Five-state wave fit','noisy_fit_pct'),('B','Bare admittance','noisy_y_pct'),
            ('C','Withheld load at p','noisy_hold_p_pct'),('D','Withheld load at q','noisy_hold_q_pct')]
    for index,(letter,title,key) in enumerate(panels):
        bottom=.575 if index<2 else .123
        left=.091 if index%2==0 else .583
        panel(fig,left-.064,bottom+.303,letter,title)
        ax=fig.add_axes([left,bottom,.372,.272])
        for j,b in enumerate(CONFIG):
            rows=sorted([r for r in chosen if r['layout']==b],key=lambda r:float(r['frequency_ghz']))
            freq=np.array([float(r['frequency_ghz']) for r in rows]);err=[float(r[key]) for r in rows]
            # Lateral offset for coincident observations. Ticks label the true joint frequency.
            xx=np.arange(len(freq))+(j-1.5)*.08
            ax.plot(xx,err,color=COL[j],lw=.95,alpha=.85,ls=('-','--','-.',':')[j])
            for xx0,ev,row in zip(xx,err,rows):
                fill='white' if row['noisy_root_status']=='nonpassive' and key in ('noisy_y_pct','noisy_hold_q_pct') else COL[j]
                ax.plot([xx0],[ev],color=COL[j],marker=MARK[j],ls='none',ms=4.5,mew=.8,mfc=fill)
        ax.set(yscale='log',ylim=(.006,150),yticks=[.01,.1,1,10,100],xticks=[0,1,2],xlim=(-.26,2.26))
        ax.set_xticklabels(['1','2.5','4']);ax.set_xlabel('Frequency (GHz)',labelpad=1.3)
        ax.set_ylabel('Relative error (%)',labelpad=.6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'));ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis='y',lw=.55,color=GRID);ax.set_axisbelow(True)
    handles=[Line2D([],[],lw=1.,ls=('-','--','-.',':')[k],color=c,marker=m,ms=4.8,label=t)
             for k,(c,m,t) in enumerate(zip(COL,MARK,LAB))]
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,.995),
               columnspacing=2.9,handlelength=2.1,borderpad=.1,fontsize=8.2)
    output(fig,'plane_errors',preview)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--grid',default='vertical',choices=PRIMARY)
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    data=read_csv(TABLES/'reference.csv')
    sections(a.grid,data,a.preview);diagnostics(a.grid,data,a.preview)
