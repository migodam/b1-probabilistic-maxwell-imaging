"""Dimension bounds and calibration perturbations. Only small, analytic matrices and theorem tables."""
from pathlib import Path
import numpy as np,csv,time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
from frames import design
X=Path(__file__).resolve().parent
ink='#153448';mild='#526b7e';teal='#007a6a';accent='#b9492e';blue='#436698'
def rows(k):return list(csv.DictReader((X/'evidence'/(k+'.csv')).open()))
def axes(ax):
    for k in ax.spines:ax.spines[k].set_visible(False)
    ax.tick_params(length=0,labelsize=10,colors=mild,pad=5)
    ax.set_axisbelow(True)
def save(fig,key):
    (X/'figures').mkdir(exist_ok=True)
    fig.savefig(X/'figures'/(key+'.png'),dpi=186)
    fig.savefig(X/'figures'/(key+'.pdf'))
    plt.close(fig)
def heading(fig,label,title,sub):
    fig.text(.051,.945,'PORT–MAXWELL    /    P5-v2    •    '+label,fontsize=10,c=teal,weight='bold')
    fig.text(.051,.859,title,fontsize=20,c=ink,weight='bold')
    fig.text(.051,.802,sub,fontsize=10.4,c=mild)
def frames():
    fig,ax=plt.subplots(1,2,figsize=(12.2,6.2))
    fig.subplots_adjust(left=.082,right=.967,wspace=.27,top=.675,bottom=.215)
    heading(fig,'FIVE STANDARDS','A unique calibration can still amplify measurement error',
       'Left, ideal subspace constraints at four ports.   Right, independent coupled networks under the same projector perturbation.')
    a,b=ax;axes(a);axes(b)
    I=np.eye(4);L=2*I-np.roll(I,1,1)-np.roll(I,-1,1)
    gs=[np.vstack([q,I]) for q in [I*0,I,2*I,np.diag([.25,.75,1.5,2.5]),.5*(I+L)]]
    rec=[]
    for i in range(1,6):
        A=np.vstack([design(g,g) for g in gs[:i]])
        rank=int(np.linalg.matrix_rank(A,tol=1.e-11));rec.append(dict(count=i,rank=rank,nullity=64-rank))
    with (X/'evidence/standards.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rec[0]),lineterminator='\n');w.writeheader();w.writerows(rec)
    a.set_title('Dimensions left after each standard',loc='left',fontsize=12,c=ink,weight='bold',pad=14)
    a.grid(axis='y',color='#e2e9ef')
    a.bar(np.arange(5),[r['nullity'] for r in rec],width=.56,color=[blue]*4+[teal])
    for j,r in enumerate(rec):a.text(j,r['nullity']+1.5,str(r['nullity']),ha='center',weight='bold',color=ink)
    a.set_ylim(0,56);a.set_xticks(range(5),['Zero','Identity','Twice I','Diagonal','Ring'])
    d=[r for r in rows('frames') if r['case'].startswith('coupled') and float(r['eps'])>0]
    b.set_title('Reference-plane S   /   spectral error',loc='left',fontsize=12,c=ink,weight='bold',pad=14)
    x=np.array([float(r['kappa']) for r in d])
    y=np.array([float(r['error']) for r in d])
    b.set_ylim(3e-8,.18);b.set_xlim(.53,19000)
    b.loglog(x,y,marker='o',color=teal,lw=2,ms=7,label='Recovered')
    b.loglog(x[:-1],[float(r['bound']) for r in d[:-1]],marker='s',ls='--',color=blue,lw=1.7,ms=6,label='Certified ceiling')
    b.legend(frameon=False,ncol=2,fontsize=9,loc='lower right')
    b.grid(which='major',color='#e2e9ef');b.tick_params(which='minor',length=0)
    b.set_xlabel('Condition number of the upstream map',labelpad=8,color=mild)
    b.text(13000,.005,'Not certified',ha='right',c=accent,fontsize=10)
    fig.text(.05,.055,'The last dimension is one complex scale.   Perturbation size = 10⁻⁷.   Connections join discrete examples only.',fontsize=9.8,c=mild)
    save(fig,'standards')
def info():
    fig,aa=plt.subplots(1,2,figsize=(12.6,6.55),sharey=True)
    fig.subplots_adjust(left=.274,right=.966,top=.662,bottom=.16,wspace=.21)
    heading(fig,'INFORMATION LIMITS','Even perfect waves cannot identify the entire material box',
       'Worst case over all admissible contrasts.  A red bar rules out the requested guarantee.  Other bars leave it undecided.')
    labs=['12³    Fit band','12³    All waves','24³    Fit band','24³    All waves','24³    All waves + block means','24³    Fit + overlapping means','24³    All + overlapping means']
    cols=[('rel_l2_lower','Lower bound on worst Rel-L2',.30),('iou_upper','Upper bound on worst IoU',.70)]
    for i,(ax,(key,title,thr)) in enumerate(zip(aa,cols)):
        axes(ax)
        data=np.array([float(r[key]) for r in rows('information')])
        yy=np.arange(len(labs));ax.set(ylim=(6.7,-.7),xlim=(0,1.18));ax.set_xticks([0,.25,.5,.75,1])
        ax.set_yticks(yy,labs)
        ax.set_title(title,loc='left',pad=10,color=ink,fontsize=11.7,weight='bold')
        ax.grid(axis='x',color='#e6edef')
        ax.barh(yy,data,color=[accent if (v-thr)*(1 if i==0 else -1)>0 else blue for v in data],height=.54)
        ax.axvline(thr,ls='--',color=ink,lw=1.3)
        ax.text(thr,6.71,' %.2f'%thr,va='center',color=ink,fontsize=8.8,weight='bold')
        for j,v in enumerate(data):ax.text(v+.025,j,'%.3f'%v,va='center',fontsize=9.5,color=ink,bbox=dict(facecolor='white',ec='none',pad=.8))
    fig.text(.051,.043,'All waves include H1 and H2.   The last three rows grant additional true material means, unavailable in the actual inversion.',c=mild,fontsize=9.8)
    save(fig,'information')
if __name__=='__main__':
    frames();time.sleep(.8);info()
