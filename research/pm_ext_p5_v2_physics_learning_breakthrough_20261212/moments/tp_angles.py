"""Post-exposure diagnostic on the measured TP files. Only aggregate differences are written."""
from pathlib import Path
import csv,time,json,math
import numpy as np
D=Path(__file__).resolve().parent
U=D.parent
S=D.parents[2]/'.artifacts'
J=S/U.name/'fresnel_moments'
E=D/'evidence'
def dump(name,rows):
    with (E/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def vector(x,y):
    mag=np.abs(x);ref=np.abs(y)
    radial=(mag-ref)**2
    turn=2*(ref*mag-np.real(x*y.conj()))
    total=np.abs(x-y)**2
    assert np.allclose(total,radial+turn,rtol=1.e-11,atol=1.e-14)
    return np.stack([total,radial,turn])
def study():
    for tag in ('forward','reverse'):
        assert json.loads((J/tag/'clock_sealed.json').read_text())
    states=list(csv.DictReader((U/'fresnel_moments/state_scores.csv').open()))
    full=[];pieces=[]
    tick=time.perf_counter();cput=time.process_time()
    for obj,objid in [('TwoCubes','target-01'),('CubeSpheres','target-03')]:
        observed={}
        with (S/f'port_maxwell_gpu_fresnel_20261207/raw/{obj}_TP.exp').open() as f:
            for line in f:
                fields=line.split()
                if not fields:continue
                p,t,a,w=(float(v) for v in fields[:4]);mhz=round(w*1000)
                if mhz not in [7500,7750,8000]:continue
                observed[(mhz,round(p)%360,round(t),round(a)%360,1)]=complex(*map(float,fields[8:]))
        assert len(observed)==6561
        keys=sorted(observed)
        k=np.asarray(keys);y=np.array([observed[t] for t in keys])
        nz=np.abs(y)**2;den=nz.sum()
        directions,ii=np.unique(k[:,1:3],axis=0,return_inverse=True);ii=ii.reshape(-1)
        df=np.unique(k[:,0])
        assert len(directions)==81 and (np.bincount(ii)==81).all()
        for tag in ('forward','reverse'):
            energy={}
            for mode in ('common5','primary'):
                for arm in ('B','D','C'):
                    q,=[r for r in states if r['instance']==tag and r['target']==obj and r['arm']==arm and
                        (r['step']=='5' if mode=='common5' else r['source']=='primary')]
                    with np.load(J/tag/objid/arm/q['readout_file']) as p:
                        pred=dict(zip(map(tuple,p['keys'].astype(int)),p['waveform']))
                    assert set(pred)==set(keys)
                    energy[mode,arm]=vector(np.array([pred[t] for t in keys]),y)
                    assert abs(math.sqrt(energy[mode,arm][0].sum()/den)-float(q['own_tp']))<1e-10
            for unit in ['common5','primary','B_later']:
                for a,b in ([('B','B')] if unit=='B_later' else [('D','C'),('B','D'),('B','C')]):
                    v=energy['primary' if unit=='B_later' else unit,a]
                    w=energy['common5' if unit=='B_later' else unit,b]
                    meta=dict(target=obj,instance=tag,mode=unit,method=a,ref=b)
                    gaps=v-w
                    delta=gaps.sum(1)/den
                    per_dir=np.stack([np.bincount(ii,weights=h)/den for h in gaps])
                    assert np.allclose(per_dir.sum(1),delta,atol=1.e-13,rtol=1.e-11)
                    for j,(phi,theta) in enumerate(directions):
                        pieces.append(dict(**meta,azimuth=phi,polar=theta,
                             error=per_dir[0,j],modulus=per_dir[1,j],angle=per_dir[2,j]))
                    per_freq=np.array([gaps[0,k[:,0]==v0].sum()/den for v0 in df])
                    residual=delta[0]-per_dir[0];s=abs(delta[0])>1e-12
                    order=np.argsort(-np.sign(delta[0])*per_dir[0])
                    sums=delta[0]-per_dir[0,order].cumsum()
                    flips=np.flatnonzero(np.sign(delta[0])*sums<=1e-13)
                    earliest=int(flips[0]+1) if s and len(flips) else None
                    full.append(dict(**meta,gap_squared=delta[0],gap_radial=delta[1],gap_angular=delta[2],
                        pct_points=100.*(np.sqrt(v[0].sum()/den)-np.sqrt(w[0].sum()/den)),
                        directions=81,favor_first=int(sum(per_dir[0]<-1e-13)),favor_second=int(sum(per_dir[0]>1e-13)),
                        max_absolute_one=float(abs(per_dir[0]).max()),min_delete_tie_or_flip=earliest,
                        sign_survives_each_direction=int((np.sign(delta[0])*residual>1.e-13).all()) if s else None,
                        sign_survives_each_frequency=int((np.sign(delta[0])*(delta[0]-per_freq)>1.e-13).all()) if s else None,
                        f7500=per_freq[0],f7750=per_freq[1],f8000=per_freq[2]))
            delay=(time.process_time()-cput)/.21-(time.perf_counter()-tick)
            if delay>.05:time.sleep(delay)
    dump('tp_angles',pieces);dump('tp_angle_check',full)
    assert len(pieces)==28*81
    for q in full:
        if q['instance']=='forward' and q['mode']!='primary':
            print(q['target'],q['mode'],q['method']+q['ref'],
                *(round(q[k],6) if q[k] is not None else '-' for k in 'pct_points gap_squared gap_radial gap_angular favor_first favor_second min_delete_tie_or_flip sign_survives_each_frequency'.split()))
def render():
    from figures import plt,top,zhtext,save,zh,clean,INK,GRAY,SEA,RD,LinearSegmentedColormap,ScalarMappable
    from matplotlib.colors import SymLogNorm
    a=[r for r in csv.DictReader((E/'tp_angles.csv').open()) if r['instance']=='forward']
    selected=[q for q in a if q['mode']=='common5' or q['mode']=='B_later']
    vmax=max(1.e-4,max(abs(float(q['error'])) for q in selected))
    cmap=LinearSegmentedColormap.from_list('delta',['#08726d','#54bdae','#f9f8f4','#f8ad82','#b0392b'])
    norm=SymLogNorm(1.e-4,vmin=-vmax,vmax=vmax)
    fig=plt.figure(figsize=(13.,8.6))
    top(fig,'07    /   FRESNEL   •   TP','是少数几个角度，还是整组未见波一起变差',
        '每小格对应一个发射方向的 27 个接收角和三个带外频点。取前者减后者，红色表示误差增大。各格相加得到相对误差平方之差。')
    for i,obj in enumerate(('TwoCubes','CubeSpheres')):
        for j,(key,arm,peer,title) in enumerate([
             ('common5','D','C','局部先验 D − 纯物理 C'),('common5','B','D','神经场 B − 局部先验 D'),
             ('common5','B','C','神经场 B − 纯物理 C'),('B_later','B','B','神经场终点 − 序号 5')]):
            h=[t for t in selected if (t['target'],t['mode'],t['method'],t['ref'])==(obj,key,arm,peer)]
            assert len(h)==81
            block=np.array([float(q['error']) for q in h]).reshape(9,9).T
            m=np.unique([int(q['polar']) for q in h]);p=np.unique([int(q['azimuth']) for q in h])
            left=.088+.221*j;y=.465-.306*i
            ax=fig.add_axes([left,y,.184,.235]);clean(ax)
            ax.imshow(block,cmap=cmap,norm=norm,origin='lower',interpolation='nearest',aspect='auto')
            ax.set_xticks([0,4,8],p[::4] if i else ['']*3)
            ax.set_yticks([0,4,8],m[::4] if j==0 else ['']*3)
            ax.tick_params(pad=3,labelsize=8)
            if j==0:ax.set_ylabel(obj,color=INK,labelpad=5,fontweight='bold')
            if i==0:zhtext(fig,left+.092,.754,title,10.7,INK,'center')
            val=block.sum()
            zhtext(fig,left+.092,y+.254,f'Δ {val:+.4f}     增 {sum(block.flatten()>1.e-13)} / 81',9.8,RD if val>0 else SEA,'center')
    cax=fig.add_axes([.681,.061,.252,.013])
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',
                    ticks=[-vmax,-.0001,0,.0001,vmax])
    cb.ax.set_xticklabels(['−%.3f'%vmax,'−10⁻⁴','0','10⁻⁴','%.3f'%vmax])
    cb.ax.tick_params(labelsize=8,length=2,pad=4,colors=GRAY)
    zhtext(fig,.056,.075,'前三列都取正序第 5 个受理状态。末列取正序 210 秒主终点与第 5 个状态之差。',9.8,GRAY)
    zhtext(fig,.056,.039,'横轴为方位角，纵轴为极角，单位为度。81 个方向属于同一件实物。色阶在零附近线性、外部对数。',9.8,GRAY)
    save(fig,'tp_angles')
if __name__=='__main__':study();render()
