"""Vector-only data and diagnostic figures."""
from paths import np, HERE, OUT, TARGETS, csv, json, Path, os
from scipy.stats import chi2
import tempfile
import shutil
cache = tempfile.TemporaryDirectory(dir=OUT)
source = Path(os.environ.get('MPLCONFIGDIR', Path.home()/'.matplotlib'))
for fontlist in source.glob('fontlist-*.json'):
    shutil.copyfile(fontlist, Path(cache.name)/fontlist.name)
os.environ['MPLCONFIGDIR'] = cache.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

NAVY='#172F4D'
GRAY='#50667D'
ORANGE='#BF502A'
TEAL='#0A7B79'
GOLD='#9A6416'
BLUE='#4467A6'
RULER='#D7E2EA'
plt.rcParams.update({'font.size':10.5,'font.family':'DejaVu Sans','svg.fonttype':'path',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AEC0CE',
                     'text.color':NAVY,'axes.labelcolor':GRAY,'xtick.color':GRAY,
                     'ytick.color':NAVY,'axes.titlecolor':NAVY,'axes.titleweight':'bold',
                     'axes.titlesize':12,'xtick.major.size':0,'ytick.major.size':0,
                     'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':9.3})
names = dict(zip(TARGETS,['Four cubes','Core–shell','Hollow cube','Two cubes','Crossed bars','Graded shell']))


def read(file):
    with (HERE/f'{file}.csv').open() as handle:
        return list(csv.DictReader(handle))


def save(fig,name):
    fig.savefig(HERE/f'{name}.svg',metadata={'Date':None})
    if os.getenv('PM_CODES_PREVIEW')=='1':
        fig.savefig(OUT/f'{name}.png',dpi=125)
    plt.close(fig)


def panels():
    summaries=[r for r in read('summary') if r['mode']=='parent']
    scores=[r for r in read('positions') if r['mode']=='parent']
    draws=[r for r in read('conditional_power') if r['position']==r['k']]
    limit=json.loads((HERE/'audit.json').read_text())['threshold']
    fig=plt.figure(figsize=(14.25,5.45))
    fig.text(.034,.925,'Automatic state correction recovered 53 of 60 wrong settings',fontsize=16.4,fontweight='bold')
    fig.text(.034,.867,'Six objects   /   24 load codes   /   four frequencies at 70 dB   /   nested faults repeat the same weak contacts',
             color=GRAY,fontsize=11.2)
    a=fig.add_axes([.063,.234,.236,.52])
    a.set_title('(a)  Unseen code prediction',loc='left',pad=15)
    a.set_xticks(np.arange(5))
    a.set_xlabel('Wrong codes in the training set',labelpad=8)
    a.set_ylabel('Median error (σ)',labelpad=8)
    a.grid(axis='y',color=RULER,linewidth=.65)
    for key,label,c,marker in [('L2','L2',NAVY,'s'), ('Student','Student t',BLUE,'^'),
                               ('adaptive','Corrected',TEAL,'o')]:
        v=[float(r[f'{key}_clean_sigma']) for r in summaries]
        a.plot(np.arange(5),v,'-',linewidth=2.2,color=c,marker=marker,markersize=5.5,
               markeredgewidth=1.5,markerfacecolor='white',label=label)
        a.text(4.2,v[-1],f'{v[-1]:.2f}',color=c,va='center',fontsize=10.4,fontweight='bold')
    a.set_xlim(-.17,4.93)
    a.set_ylim(.76,2.95)
    a.set_yticks([1.,1.5,2.,2.5])
    a.legend(loc='upper left',borderaxespad=.3)
    b=fig.add_axes([.406,.234,.255,.52])
    b.set_title('(b)  Weakest fault vs strongest null',loc='left',pad=15)
    b.set_xscale('symlog',linthresh=10)
    b.set_xlim(-11,560)
    b.axvline(limit,color=ORANGE,linestyle=(0,(4,3)),lw=1.5,zorder=2)
    b.grid(axis='x',color=RULER,linewidth=.65)
    b.set_xticks([-10,0,10,100,400],['−10','0','10','100','400'])
    b.set_xlabel('Log likelihood ratio of the mixture',labelpad=8)
    b.set_yticks(np.arange(6),[names[t] for t in TARGETS])
    b.set_ylim(5.6,-1.0)
    for j,t in enumerate(TARGETS):
        sub=[r for r in scores if r['target']==t]
        lo=max(float(r['score']) for r in sub if r['fault']=='0')
        hi=min(float(r['score']) for r in sub if r['fault']=='1')
        b.hlines(j,lo,hi,color='#98ACBD',lw=1.9)
        b.scatter([lo],[j],marker='s',s=38,color=NAVY,zorder=3)
        b.scatter([hi],[j],marker='D',s=42,color=TEAL if hi>limit else ORANGE,zorder=4)
    b.text(limit+1,-.62,'Cutoff 6.87',fontsize=9.6,color=ORANGE,va='center')
    b.legend(handles=[Line2D([],[],color=NAVY,marker='s',lw=0,label='Normal maximum'),
                      Line2D([],[],color=TEAL,marker='D',lw=0,label='Fault minimum'),
                      Line2D([],[],color=ORANGE,marker='D',lw=0,label='Missed')],
             loc='upper center',bbox_to_anchor=(.5,-.25),ncol=3,columnspacing=.65,
             handletextpad=.05,fontsize=9)
    c=fig.add_axes([.733,.234,.235,.52])
    c.set_title('(c)  Conditional detection power',loc='left',pad=15)
    c.set_xscale('log')
    c.set_xlim(2.85,75)
    c.set_ylim(0,1.07)
    c.set_xticks([3,5,10,20,40,70],['3','5','10','20','40','70'])
    c.xaxis.set_minor_locator(NullLocator())
    c.set_yticks(np.arange(5)/4,['0','25','50','75','100'])
    c.set_xlabel('Predicted Mahalanobis distance',labelpad=8)
    c.set_ylabel('Detected in simulation (%)',labelpad=6)
    c.grid(axis='y',color=RULER,linewidth=.65)
    for v in draws:
        hit=v['hit']=='1'
        x,y=float(v['projected_snr']),float(v['true_rate'])
        c.scatter([x],[y],s=32,marker='o',facecolors=TEAL if hit else ORANGE,
                  edgecolors='white',lw=.6,zorder=3)
        if not hit:
            c.annotate(f"{names[v['target']]}   {100*y:.1f}%",(x,y),xytext=(10,0),
                       textcoords='offset points',va='center',fontsize=9.5,color=ORANGE)
    fig.text(.063,.066,'24 unseen codes, clean reference',fontsize=9.3,color=GRAY)
    fig.text(.733,.066,'2,048 conditional draws per contact',fontsize=9.3,color=GRAY)
    save(fig,'code_detector')


def validation():
    scores=read('calibration')
    auc=read('roc_per_object')
    curves=read('roc')
    fig=plt.figure(figsize=(11.2,5.1))
    fig.text(.044,.92,'Perfect ranking left two weak contacts below the fixed cutoff',fontsize=15.2,fontweight='bold')
    fig.text(.044,.855,'Each ROC pools five nested conditions within one object. The calibration panel uses the true state after sealing.',
             fontsize=10.3,color=GRAY)
    a=fig.add_axes([.092,.179,.344,.545])
    a.set_title('(a)  Code-level ROC',loc='left',pad=13)
    a.plot([0,1],[0,1],color='#AFC1D0',ls='--',lw=1.1)
    for x in auc:
        v=[r for r in curves if r['target']==x['target']]
        a.step([float(r['FPR']) for r in v],[float(r['TPR']) for r in v],color=TEAL,lw=1.7,where='post')
    for y,name in [(1.,'4 objects'),(.7,'Hollow cube'),(.6,'Graded shell')]:
        a.scatter(0,y,marker='o',color=ORANGE,s=40,zorder=4)
        a.annotate(name,(0,y),xytext=(8, -13 if y==1 else 0),textcoords='offset points',
                   color=ORANGE,va='center',fontsize=9.4)
    a.text(.95,.13,'AUC 1.000 for each object',ha='right',color=TEAL,fontsize=9.8)
    a.set_xlim(-.045,1.04)
    a.set_ylim(-.035,1.055)
    ticks=np.arange(5)/4
    a.set_xticks(ticks)
    a.set_yticks(ticks)
    a.set_xlabel('False positive rate',labelpad=7)
    a.set_ylabel('True positive rate',labelpad=7)
    b=fig.add_axes([.564,.179,.397,.545])
    b.set_title('(b)  Conditional innovation energy',loc='left',pad=13)
    q=np.linspace(30,135,350)
    b.plot(q,chi2.cdf(q,80),color=NAVY,ls='--',lw=1.7,label='χ² reference, 80 d.f.')
    for flag,label,color in [('0','Normal, 660 positions',BLUE), ('1','Fault, 60 positions',ORANGE)]:
        x=np.sort([float(r['nis_true']) for r in scores if r['fault']==flag])
        b.step(x,np.arange(1,len(x)+1)/len(x),color=color,lw=1.7,label=label,where='post')
    b.set_xlabel('Whitened squared error',labelpad=7)
    b.set_ylabel('Cumulative proportion',labelpad=7)
    b.set_ylim(-.035,1.055)
    b.set_yticks(ticks)
    b.legend(loc='lower right',fontsize=9)
    save(fig,'code_roc')


if __name__=='__main__':
    panels()
    validation()
