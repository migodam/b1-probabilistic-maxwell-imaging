"""Split relative TP energy into the part orthogonal to the prediction and a complex scale term.
The measured target is used only after sealing. No refit or change to delivered waveforms."""
from pathlib import Path
import time,json,math,csv
import numpy as np
R=Path(__file__).resolve().parent
U=R.parent
S=U.parents[1]/'.artifacts'
J=S/U.name/'fresnel_transfer'
def export(file,rows):
    with (R/'evidence'/file).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader();out.writerows(rows)
def terms(x,y):
    sx,sy=np.vdot(x,x).real,np.vdot(y,y).real
    assert sx>0 and sy>0
    g=np.vdot(x,y)/sx
    e=x-y;z=y-g*x
    a=float(np.vdot(e,e).real/sy);orth=float(np.vdot(z,z).real/sy);parallel=float(abs(1.-g)**2*sx/sy)
    assert abs(a-orth-parallel)<1.e-12
    return dict(error=math.sqrt(a),squared=a,orthogonal=orth,scale=parallel,angle_sine=math.sqrt(orth),
                g_real=g.real,g_imag=g.imag,abs_g=abs(g),deg=float(np.angle(g,deg=True)))
def joint(states,obj):
    return str(min(max(int(r['step']) for r in states if r['instance']==t and r['target']==obj and r['arm']==a)
                   for a in 'CBND' for t in ['forward','reverse']))
def main():
    for tag in ('forward','reverse'):
        for f in ('primary_sealed','all_sealed','clock_sealed'):
            assert json.loads((J/tag/(f+'.json')).read_text())
    assert len(list(csv.DictReader((R/'evidence/tp_review.csv').open())))==16
    states=list(csv.DictReader((U/'fresnel_transfer/state_scores.csv').open()))
    out=[];dif=[];t=time.perf_counter();u=time.process_time()
    for obj,target in (('TwoCubes','target-01'),('CubeSpheres','target-03')):
        src=S/'port_maxwell_gpu_fresnel_20261207/raw'/(obj+'_TP.exp')
        raw={}
        for line in src.open():
            z=line.split()
            if not z:continue
            a,b,c,w=map(float,z[:4]);f=round(w*1000.)
            if f in (7500,7750,8000):raw[(f,round(a)%360,round(b),round(c)%360,1)]=complex(float(z[8]),float(z[9]))
        assert len(raw)==6561
        for tag in ('forward','reverse'):
            tasks=[r for r in states if r['instance']==tag and r['target']==obj]
            for mode in ('joint','primary'):
                case=dict(target=obj,instance=tag,mode=mode)
                curves={}
                for arm in ('C','B','N','D'):
                    eligible=[q for q in tasks if q['arm']==arm and (q['source']=='primary' if mode=='primary' else q['step']==joint(states,obj))]
                    assert len(eligible)==1
                    q=eligible[0]
                    with np.load(J/tag/target/arm/q['readout_file']) as rec:
                        key=rec['keys'];x=rec['waveform']
                    y=np.array([raw[tuple(k)] for k in key])
                    assert len(x)==len(y)==6561
                    v=terms(x,y)
                    assert abs(float(q['own_tp'])-v['error'])<1.e-10
                    out.append(dict(**case,arm=arm,step=q['step'],**v))
                    curves[arm]=v
                for ref in ('C','N','D'):
                    a,b=curves[ref],curves['B']
                    dif.append(dict(**case,ref=ref,tp_gain_pp=100*(a['error']-b['error']),
                        squared_gain=a['squared']-b['squared'],gain_orthogonal=a['orthogonal']-b['orthogonal'],
                        gain_scale=a['scale']-b['scale'],direction_better=int(b['orthogonal']<a['orthogonal'])))
                nap=(time.process_time()-u)/.22-(time.perf_counter()-t)
                if nap>.02:time.sleep(nap)
    export('tp_components.csv',out);export('tp_components_delta.csv',dif)
    for q in dif:
        if q['mode']=='joint' and q['instance']=='reverse':continue
        print(q['target'],q['instance'],q['mode'],q['ref'],*(round(q[k],5) for k in ('tp_gain_pp','gain_orthogonal','gain_scale')))
if __name__=='__main__':main()
