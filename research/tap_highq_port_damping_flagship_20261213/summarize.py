"""Derive public tables only from saved numerical outputs."""
from field import *
from contract import *
from objects3 import score
from scipy.stats import binomtest
import csv,shutil,json
E=HERE/'evidence';E.mkdir(exist_ok=True)
def read(k):
    with (ROOT/(k+'.csv')).open() as h:return list(csv.DictReader(h))
def sel(rows,**kw):return [r for r in rows if all(str(v)==str(r[k]) for k,v in kw.items())]
def arr(rows,k):return np.array([float(r[k]) for r in rows])
def group(r):
    return dict(n=len(r),**{k:int(sum(arr(r,k))) for k in ['passed','waves','projected']},
        **{k:float(np.median(arr(r,k))) for k in 'fine_rel fine_iou fine_inside fine_background fine_volume H1 H2 H1_noisy H2_noisy H1_total H2_total rel iou floor train full_clean'.split()})
def paired(a,b):
    def key(z):return (z['obj'],z['eps'],z['q'],z['snr'])
    left={key(z):z for z in a};right={key(z):z for z in b}
    assert left.keys()==right.keys() and len(left)==len(a)==len(b)
    keys=list(left)
    dif=np.array([int(left[z]['passed'])-int(right[z]['passed']) for z in keys])
    wins,loss=int(sum(dif>0)),int(sum(dif<0))
    return dict(win=wins,loss=loss,p=binomtest(wins,wins+loss).pvalue if wins+loss else 1.,
           **{f'better_{k}':sum(float(left[z][k])*s<float(right[z][k])*s for z in keys) for k,s in [('fine_rel',1),('fine_iou',-1),('H1',1),('H2',1)]})
def graded(label,length):
    for p in (ROOT/('grade_'+label)).glob('*.csv'):shutil.copyfile(p,E/(label+'_'+p.name))
    data=read('grade_'+label+'/results')
    assert len(data)==length
    return data,read('grade_'+label+'/timing')
def main():
    tabs=[]
    p,timing=graded('primary',96)
    a,ta=graded('ablation',36)
    h,th=graded('hardware',60)
    rev,rt=graded('reverse',12)
    a+=rev;ta+=rt
    split=sel(p,method='Split')
    for method in ARMS+['Reset','First','Last','Reverse']:
        rows=sel(p+a,method=method);t0=sel(timing+ta,method=method)
        tabs.append(dict(method=method,**group(rows),**paired(split,rows),clock=sum(arr(t0,'wall')),calls=sum(arr(t0,'in_time'))))
    save_csv(E/'methods.csv',tabs)
    save_csv(E/'by_peak.csv',[dict(method=m,eps=e,**group(sel(p,method=m,eps=e))) for e in [6,9,12] for m in ARMS])
    save_csv(E/'layouts.csv',[dict(layout=s,pairs=c,**group(sel(h+split,layout=s)),
                 clock=sum(arr(sel(th+sel(timing,method='Split'),layout=s),'wall'))) for s,c in zip(SIZES,[120,6,60,72,120,120])])
    ang=read('grade_primary/angles')
    table=[]
    for f in [-1,-2,0,1,2,3,4,5]:
        for e in (0,6,9,12):
            r=sel(ang,fi=f,noisy=1);r=sel(r,eps=e) if e else r
            pre,post=[sel(r,h=h) for h in (0.,12.)]
            assert len(pre)==len(post)==(4 if e else 12)
            table.append(dict(fi=f,eps=e,n=len(pre),flips=sum((arr(pre,'gradient')<0)&(arr(post,'gradient')>0)),
                     positive_0=sum(arr(pre,'gradient')>0),positive_12=sum(arr(post,'gradient')>0),
                   **{key+'_'+str(k):np.median(arr(g,key)) for k,g in [(0,pre),(12,post)] for key in ('tangent','gradient','slope','rem')}))
    save_csv(E/'sign.csv',table)
def extra():
    for key in ['equal_calls','independent']:shutil.copyfile(ROOT/'replay'/(key+'.csv'),E/(key+'.csv'))
    out=[];gap=[]
    for p in read('grade_primary/results'):
        i=int(p['obj']);s=p['method']
        saved=np.load(ROOT/'fit_primary'/(stem(int(p['batch']),s,'F16')+'.npz'))
        x=saved['x'][int(p['row'])]
        T=np.load(ROOT/'replay'/f'{s}_{i}.npz')['T']
        base=f'i{i}_q300_e{p["eps"]}.npz'
        v=np.load(ROOT/'primary'/base)
        for folder in ('primary','repeat','fine20'):
            if folder=='fine20' and i not in (7,9):continue
            z=np.load(ROOT/folder/base)
            row=dict(obj=i,method=s,res=len(z['x']),**score(x,z['x']));pair=dict(obj=i,res=len(z['x']))
            for k,ix in [('train',(slice(None,-1),slice(M))),('H1',(slice(None,-1),slice(M,None))),('H2',(-1,slice(M)))]:
                Y=z['T'][ix];U=v['T'][ix]
                d=norm(Y-z['T0'][ix]);e=norm(U-v['T0'][ix])
                row[k]=norm(T[ix]-Y)/d
                pair[k+'_floor']=norm(Y-U)/(d+e)
                pair[k+'_change']=norm(Y-U)/e
                if folder=='primary' and k!='train':assert abs(row[k]-float(p[k]))<1.e-5
            row['passed']=int(row['H1']<.3 and row['H2']<.3 and row['fine_rel']<.5 and row['fine_iou']>.5)
            if folder=='primary':assert row['passed']==int(p['passed'])
            out.append(row)
            if s=='Split' and folder!='primary':gap.append(pair)
    save_csv(E/'sensitivity.csv',out);save_csv(E/'mesh_gap.csv',gap)
def phase():
    data,t=graded('phase',1600)
    out=[]
    for q in [30,100,300,1000]:
        for e in [4,6,9,12]:
            for s in (40,50,60,70,np.inf):
                for m in ('DBIM','Hop','CIE','Port','Split'):
                    sub=sel(data,q=q,eps=e,snr=s,method=m)
                    assert len(sub)==4
                    out.append(dict(q=q,eps=e,snr=s,method=m,**group(sub)))
    save_csv(E/'cells.csv',out)
def copytables():
    for p in (ROOT/'physical').glob('*.csv'):shutil.copyfile(p,E/p.name)
    shutil.copyfile(ROOT/'flip/angle.csv',E/'dev_directions.csv')
    dev=[]
    for folder in ('dev0','dev1','dev1b','dev2','below'):
        for p in sorted((ROOT/folder).glob('*.csv')):
            r=read(folder+'/'+p.stem);f=np.load(p.with_suffix('.npz'))
            for j,z in enumerate(r):
                dev.append(dict(cohort=folder,method=p.stem,object=-(j+1),seconds=float(f['wall']),train=f['train'][j],**z))
    save_csv(E/'development.csv',dev)
    for label in ['primary','phase','hardware','ablation','reverse']:
        for p in sorted((ROOT/('fit_'+label)).glob('machine*.json')):shutil.copyfile(p,E/(label+'_'+p.name))
    ledger=[]
    for folder in ('primary','phase','repeat','fine20','explore','meshdev','devcheck'):
        for path in sorted((ROOT/folder).glob('*.npz')):
            v=np.load(path);z=v['log']
            ledger.append(dict(folder=folder,file=path.name,n=len(v['x']),freq=len(z),q=int(v['q']),peak=int(v['peak']),
                  seconds=float(v['wall']),worst=max(z[:,3]),asym=max(z[:,4]),norm_s=max(z[:,5])))
    save_csv(E/'acquisition.csv',ledger)
if __name__=='__main__':
    for call in sys.argv[1:] or ['main','extra','phase','copytables']:globals()[call]()

