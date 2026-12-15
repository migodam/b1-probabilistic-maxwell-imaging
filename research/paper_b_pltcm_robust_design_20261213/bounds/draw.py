"""Two quantitatively scaled vector plates. English labels for manuscript reuse."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from audit import tags,readcsv,OUT
from certify import Trial,State,stack
import numpy as np
import scipy.linalg as la
import sys
from pathlib import Path
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#8997A3','xtick.color':'#3C5260','ytick.color':'#243D4B',
                     'svg.fonttype':'path','svg.hashsalt':'portlimits','pdf.fonttype':42})
ink='#162F40';cols={'S':'#185C88','T':'#B94821'}
wash='#F1F5F8';line='#DDE6EB'
def panel(ax,ymax,xlim):
    ax.set_ylim(ymax-.36,-.66);ax.set_xlim(*xlim)
    ax.set_yticks([]);ax.tick_params(length=0,pad=5)
    for j in range(ymax):
        if j%2==0:ax.axhspan(j-.48,j+.48,color=wash,zorder=-3)
    ax.set_axisbelow(True);ax.grid(axis='x',color=line,lw=.8)
def interval(ax,letter,y,lo,hi,side=True,big=0):
    color=cols[letter];off=.14 if not big else .17
    yp=y+(-off if letter=='S' else off)
    ax.plot([lo,hi],[yp,yp],color=color,lw=1.5+big,solid_capstyle='butt')
    ax.plot(lo,yp,'o',color=color,ms=5.0+big,mew=0)
    ax.plot(hi,yp,'|',color=color,ms=9+big,mew=1.5)
    x=lo if side else hi
    ax.annotate(f'{lo}–{hi}' if lo!=hi else str(lo),xy=(x,yp),xytext=(-7 if side else 7,0),
                textcoords='offset points',ha='right' if side else 'left',va='center',
                color=color,fontsize=8.5+big,fontweight='bold')
def header(fig):
    fig.text(.22,.889,'S     Centred strips',color=cols['S'],fontweight='bold')
    fig.text(.464,.889,'T     Offset, tilted strips',color=cols['T'],fontweight='bold')
    fig.text(.735,.889,'●   Feasible       │   Upper bound',color=ink,fontsize=9)
def export(fig,path):
    fig.savefig(path,metadata={'Date':None})
    if '--preview' in sys.argv:fig.savefig(path.with_suffix('.png'),dpi=125)
    plt.close(fig)
def cross(path):
    records=tags('intervals.csv')
    labels=[('flat','Flat roof'),('roof','Indented roof'),('prism','24-sided enclosure'),
            ('one','3.15 GHz only'),('narrow','3.00 and 3.15 GHz'),
            ('uniform','Uniform medium'),('offset','Offset inclusion'),
            ('two_drives','2 drives'),('eight_drives','8 drives'),
            ('binary','2 load states'),('four_states','4 load states'),
            ('p8_binary','8 strips, 2 states'),('p16_binary','16 strips, 2 states')]
    fig=plt.figure(figsize=(10.25,6.8))
    fig.text(.04,.945,'Detectable material directions across hardware and background',color=ink,
             fontsize=14.5,fontweight='bold')
    header(fig)
    a=fig.add_axes([.21,.105,.495,.715]);b=fig.add_axes([.748,.105,.220,.715])
    panel(a,len(labels),(21,116));panel(b,len(labels),(0,73))
    for i,(key,label) in enumerate(labels):
        a.text(19,i,label,ha='right',va='center',color=ink,fontsize=9.5)
        for arm in 'ST':
            rec=records[key+'_'+arm];color=cols[arm]
            interval(a,arm,i,int(rec['lower']),int(rec['upper']),arm=='S')
            odd=int(rec['odd20']);pos=i+(-.145 if arm=='S' else .145)
            if odd:b.barh(pos,odd,.19,color=color)
            b.text(odd+1.3,pos,str(odd),color=color,ha='left',va='center',fontsize=8.1)
    a.set_xticks(range(30,111,10));b.set_xticks([0,20,40,60])
    a.set_title('(a)  Full-space rank interval',loc='left',fontweight='bold',fontsize=10.5,pad=8,color=ink)
    b.set_title('(b)  Odd rank, 20 slots',loc='left',fontweight='bold',fontsize=10.5,pad=8,color=ink)
    fig.text(.04,.028,'Each row fixes 320 source-dwell units. Echo power is unrestricted. Intervals bound the optimum and carry no sampling interpretation.',fontsize=8.3,color=ink)
    export(fig,path)
def continuous(path):
    records=tags('intervals.csv')
    limits={q['arm']:q for q in readcsv('continuous.csv')}
    fig=plt.figure(figsize=(10.25,4.32))
    fig.text(.04,.938,'Binary switching on T exceeds the continuous-load ceiling of S',color=ink,fontsize=14.2,fontweight='bold')
    fig.text(.04,.877,'Eight strips    /    four fixed drives    /    four independent terminations    /    3.15 GHz    /    total dwell 80',fontsize=9.4,color=ink)
    a=fig.add_axes([.152,.205,.355,.565]);b=fig.add_axes([.646,.205,.319,.565])
    panel(a,4,(20,40));a.set_xticks([20,24,28,32,36,40])
    for r,x in enumerate(['Two states','Three states','Four states','Continuous']):
        a.text(19.4,r,x,ha='right',va='center',fontsize=9.2,color=ink)
        for arm in 'ST':
            rec=records['p8_'+str(min(r+2,4))+'_'+arm]
            hi=int(rec['upper'] if r!=3 else limits[arm]['cap'])
            interval(a,arm,r,int(rec['lower']),hi,arm=='S',big=1)
    a.axvline(30,color=cols['S'],ls='--',lw=1,zorder=-1)
    a.set_title('(a)  Certified intervals for the optimum',loc='left',fontweight='bold',fontsize=10.4,pad=8,color=ink)
    a.set_xlabel('Number of directions',labelpad=5,color=ink,fontsize=9)
    b.set_title('(b)  All 16 binary codes, equal dwell',loc='left',fontweight='bold',fontsize=10.4,pad=8,color=ink)
    b.set_yscale('log');b.set_axisbelow(True)
    b.grid(which='major',color=line,lw=.75);b.axhline(1,color=ink,lw=1,ls='--')
    b.set_xlim(18,38);b.set_xticks([18,22,26,30,34,38]);b.set_xlabel('Singular direction',labelpad=5,color=ink,fontsize=9)
    b.set_ylabel('Whitened response',labelpad=3,color=ink,fontsize=9)
    for arm in 'ST':
        op=State(Trial('binary',m=8,L=2,fs=(3.15,)),arm,3.15)
        A=stack([op],np.arange(16)[None]);s=la.svdvals(A)
        num=int(sum(s>=1))
        b.plot(np.arange(18,39),s[17:38],'-o',lw=1.8,ms=3.6,color=cols[arm])
        b.plot(num,s[num-1],'o',ms=7,mfc='white',mec=cols[arm],mew=1.5)
        b.annotate(f'{arm}  {num}',xy=(num,s[num-1]),xytext=(5,8),textcoords='offset points',color=cols[arm],fontweight='bold',fontsize=9)
    b.set_ylim(.011,24);b.set_yticks([.02,.1,1,10],['0.02','0.1','1','10'])
    b.tick_params(length=0,pad=4,which='both')
    fig.text(.048,.042,'S   Centred',color=cols['S'],fontweight='bold')
    fig.text(.202,.042,'T   Offset, tilted',color=cols['T'],fontweight='bold')
    fig.text(.406,.042,'●   Feasible      │   Upper bound          Both arms use the same source budget.',color=ink,fontsize=8.7)
    export(fig,path)
def matched(path):
    bounds=tags('intervals.csv')
    joint={r['arm']:int(r['rank']) for r in readcsv('matched.csv') if r['label']=='joint'}
    old={(r['background'],r['arm']):int(r['rank']) for r in readcsv('parent_plan.csv')}
    fig=plt.figure(figsize=(10.25,4.0))
    fig.text(.04,.927,'Changing strip geometry exceeds the fixed-array ceiling at equal echo levels',fontsize=13.3,fontweight='bold',color=ink)
    a=fig.add_axes([.138,.205,.33,.56]);b=fig.add_axes([.62,.205,.33,.56])
    for ax in (a,b):
        panel(ax,3,(0,90));ax.set_ylim(2.55,-.55)
        ax.set_xticks([0,15,30,45,60,75,90]);ax.set_xlabel('Detectable material directions',fontsize=9)
    a.set_title('(a)  Six arrays at common echo levels',loc='left',fontweight='bold',fontsize=10.2,pad=10,color=ink)
    b.set_title('(b)  Original arrays and retained plans',loc='left',fontweight='bold',fontsize=10.2,pad=10,color=ink)
    def row(ax,y,label,s,cap,t):
        ax.text(-2,y,label,ha='right',va='center',color=ink)
        ax.barh(y-.145,s,.195,color=cols['S']);ax.barh(y+.145,t,.195,color=cols['T'])
        ax.plot([s,cap],[y-.145]*2,ls=(0,(2,1)),color=cols['S'],lw=1.8)
        ax.plot(cap,y-.145,'|',ms=11,mew=1.8,color=cols['S'])
        for r,x,letter in [(-.145,s,'S'),(.145,t,'T')]:
            ax.text(x-1.5,y+r,str(x),fontsize=8.5,color='white',fontweight='bold',va='center',ha='right')
        ax.text(cap+2,y-.145,str(cap),fontsize=9.3,color=cols['S'],fontweight='bold',va='center',ha='left')
    for y,(k,label) in enumerate([('flat','Flat roof'),('roof','Indented'),('prism','24 sides')]):
        row(a,y,label,joint[k+'_S'],int(bounds[k+'_S']['upper']),joint[k+'_T'])
    for y,(k,label) in enumerate([('air','Empty'),('uniform','Uniform'),('offset','Off-centre')]):
        row(b,y,label,old[k,'S1'],int(bounds[('flat' if k=='air' else k)+'_S']['upper']),old[k,'S2'])
    fig.text(.08,.035,'■   Centred strips, delivered',color=cols['S'],fontweight='bold',fontsize=9.2)
    fig.text(.37,.035,'┊   Centred strips, all-code upper bound',color=cols['S'],fontweight='bold',fontsize=9.2)
    fig.text(.71,.035,'■   Offset, tilted strips, delivered',color=cols['T'],fontweight='bold',fontsize=9.2)
    export(fig,path)
if __name__=='__main__': 
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('cross.svg')
    cross(path);continuous(path.with_name('continuous.svg'));matched(path.with_name('matched.svg'))
