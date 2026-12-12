"""Plot paired V8 and V7 diagnostics. Input is replay.py output only."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
NAVY='#173453'
TEAL='#007A78'
ORANGE='#CC5421'
SLATE='#50687F'
GRID='#D6E1E8'
PURPLE='#6B59A6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#A3B4C3',
    'axes.labelcolor':NAVY,'axes.titlecolor':NAVY,'axes.titlepad':10,
    'xtick.color':SLATE,'ytick.color':SLATE,'axes.titleweight':'bold','axes.titlesize':11,
    'legend.frameon':False,'legend.fontsize':8.8,'text.color':NAVY,
    'pdf.fonttype':42,'ps.fonttype':42,'axes.axisbelow':True})
def read(name):
    with (OUT/name).open() as file:
        return list(csv.DictReader(file))

def label(ax,x,y,text,offset,col,ha='left'):
    ax.annotate(text,(x,y),xytext=offset,textcoords='offset points',ha=ha,
                va='center',fontsize=8.6,color=col,fontweight='normal',bbox=dict(facecolor='white',alpha=.9,pad=.1,edgecolor='none'))

def figure():
    data=read('link_and_deletions.csv')
    x30=read('extension_scan30.csv')
    spectra=np.load(OUT/'material_spectra.npz')
    qrows=[r for r in read('v7_spectra.csv') if r['snr']=='80' and
           ('fixed_archived_foster' in r['design'] or r['design']=='closed_v61')]
    qrows=sorted(qrows,key=lambda r:float(r['background_q']))
    f,axes=plt.subplots(2,2,figsize=(11.1,6.8))
    f.subplots_adjust(left=.072,right=.985,bottom=.09,top=.935,wspace=.21,hspace=.45)
    a,b,c,d=axes.ravel()
    for ax in axes.ravel():
        ax.grid(axis='y',color=GRID,lw=.7)
        ax.tick_params(length=3,pad=4)
    a.set_title('(a)  Match the reference and the acquisition',loc='left')
    colors={'weak':SLATE,'near':TEAL,'closed_modal':ORANGE}
    cases={'weak':'Original PEC','near':'Open near field','closed_modal':'Closed'}
    for key in colors:
        r=next(r for r in data if r['fixture']==key and r['anchor']=='development')
        r30=next(r for r in x30 if r['fixture']==key)
        old=(float(r['first_db']),int(r['effective']))
        new=(float(r30['first_db']),int(r30['effective']))
        a.plot([old[0],new[0]],[old[1],new[1]],color=colors[key],lw=1.2)
        a.scatter(*old,s=38,c=colors[key],marker='o',zorder=3)
        a.scatter(*new,s=39,facecolors='white',edgecolors=colors[key],marker='s',lw=1.45,zorder=3)
        if key=='weak': label(a,*new,cases[key],(7,0),colors[key])
        if key=='near': label(a,*new,cases[key],(-10,-6),colors[key],'right')
        if key=='closed_modal': label(a,*new,cases[key],(0,12),colors[key],'center')
    a.legend(handles=[Line2D([],[],color=NAVY,linestyle='',marker='o',markersize=5,label='15 codes, development'),
                      Line2D([],[],color=NAVY,linestyle='',marker='s',markerfacecolor='white',markersize=5,
                             label='30 codes, empty (P6)')],loc='upper left',borderaxespad=.35)
    a.set(xlabel='First-return RMS (dB)',ylabel='Detectable material directions',
          xlim=(-42,-21.5),ylim=(48,95),xticks=[-40,-35,-30,-25],yticks=[50,60,70,80,90])

    b.set_title('(b)  The spectrum near the detection threshold',loc='left')
    near=spectra['near_development_dropnone_effective']
    closed=spectra['closed_modal_development_dropnone_effective']
    eq=near*np.linalg.norm(closed)/np.linalg.norm(near)
    b.axhline(1,color=NAVY,lw=1)
    for s,col,style,name,shift in ((near,TEAL,'-','Open near field',(3,12)),
             (eq,TEAL,'--','Open, equal trace',(1,12)),(closed,ORANGE,'-','Closed',(3,12))):
        x=np.count_nonzero(s>=1)
        b.semilogy(np.arange(1,len(s)+1),s,style,color=col,lw=1.9,label=name)
        b.scatter(x,s[x-1],color=col,s=20,zorder=4)
        label(b,x,s[x-1],str(x),shift,col)
    b.set(xlim=(32,102),ylim=(.035,120),xlabel='Singular-value index',
          ylabel='Whitened singular value',xticks=[40,50,60,70,80,90,100],yticks=[.1,1,10,100])
    b.set_yticklabels(['0.1','1','10','100'])
    b.yaxis.set_minor_locator(NullLocator())
    b.legend(loc='upper right',borderaxespad=.4)

    c.set_title('(c)  Delete PEC modes at fixed matching',loc='left')
    samples=[r for r in data if r['fixture']=='closed_modal' and r['anchor']=='development']
    names={'none':'Intact','101':'Remove 101','110':'Remove 110','011':'Remove 011','101+110+011':'Remove all three'}
    offsets={'none':(-7,2),'101':(-7,0),'110':(-7,0),'011':(-7,-3),'101+110+011':(9,0)}
    for r in samples:
        k=r['drop']
        col=ORANGE if k=='none' else (SLATE if '+' in k else PURPLE)
        x,y=float(r['first_db']),int(r['thermal'])
        c.scatter(x,y,s=44,color=col,marker='o' if k=='none' else 'D')
        label(c,x,y,names[k],offsets[k],col,'right' if offsets[k][0]<0 else 'left')
    c.set(xlim=(-48,-23),ylim=(40,68),yticks=[40,45,50,55,60,65],
          xlabel='First-return RMS (dB)',ylabel='Detectable directions, thermal only')
    c.text(.03,.97,'15 codes, development',transform=c.transAxes,ha='left',va='top',color=SLATE,fontsize=8.5)

    d.set_title('(d)  Vary background loss at fixed matching',loc='left')
    x=np.array([float(r['first_db']) for r in qrows])
    y=np.array([int(r['switch']) for r in qrows])
    d.plot(x,y,'o-',markeredgecolor='white',color=NAVY,lw=1.8,ms=7)
    d.scatter(x[-1],y[-1],s=48,c=ORANGE,edgecolor='white',zorder=3)
    d.text(.03,.97,'20 codes, empty, 80 dB',transform=d.transAxes,ha='left',va='top',color=SLATE,fontsize=8.5)
    for i,delta in ((0,(15,0)),(1,(-29,11)),(3,(-42,8)),(-1,(-25,-15))):
        val=float(qrows[i]['background_q'])
        label(d,x[i],y[i],f'$Q_{{b}}$ = {val:.0f}',delta,ORANGE if i==-1 else NAVY)
    d.set(xlim=(-57,-22),ylim=(42,68),xlabel='First-return RMS (dB)',ylabel='Detectable directions, switch noise',
          xticks=[-55,-50,-45,-40,-35,-30,-25],yticks=[45,50,55,60,65])
    for ext in ('pdf','png'):
        f.savefig(HERE/f'legacy_diagnostics.{ext}',dpi=225)
    plt.close(f)
if __name__=='__main__':
    figure()
