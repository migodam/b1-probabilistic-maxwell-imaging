"""Exploratory post-unsealing interventions. No observation labels passed to refinement."""
import grade
from surface import *
from caps import Clipped
from run import ROOT,bundle
import subprocess
def swap(op,dest,tgt,source,tail):
    base=ROOT/'blind/fits'/(tgt+'_'+source+'.npz')
    packet=ROOT/'fresh/legal'/(tgt+'.npz')
    hist=grade.read_csv(base.with_suffix('.csv'))
    warm=min([j for j,row in enumerate(hist) if row['label']=='voxel'],key=lambda j:float(hist[j]['train']))
    cut=next((row for row in hist if row['label']!='voxel'),hist[-1])
    t=Timed(op,packet,dest,90.,float(cut['assembly']))
    t.t0-=float(cut['sec']);t.cpu-=float(cut['cpu'])
    with np.load(base) as saved:
        x=saved['z'] if int(saved['idx'])==warm else saved['pre_'+str(warm)]
        assert saved['sha'].item()==t.sha
    v=op.material(x,20)
    t.phy.start(H0,0.,6)
    t.log(v,0.,0.,6,x,20,'voxel')
    assert abs(t.best-float(hist[warm]['train']))<1.e-10
    first=grade.read_csv(base.with_suffix('.seeds.csv'))[0]
    if int(first['rank'])==1:
        z=np.array(json.loads(first['seed']))
        tag=first['tag']
        _,lo,hi=init(tag,x,20)
        try:optimize(t,Clipped(op,32),(float(first['relative']),tag,z,lo,hi),tail)
        except TimeoutError:t.rows[-1]['reason']='timeout'
    t.finish(render)
def run():
    op=Cosine()
    base=ROOT/'swaps'
    seal,jobs=grade.read_seal(ROOT/'blind')
    keys=[('Port','Bare'),('Soft','Bare'),('SoftPort','Bare'),('Bare','SoftPort'),('DBIM','SoftPort'),('CIE','SoftPort')]
    names=sorted(set(t for t,m,f in jobs))
    assert len(names)==12
    if not (base/'sealed.json').exists():
        for t in names:
            for source,tail in keys:
                dest=base/'fits'/(t+'_'+source+'To'+tail)
                if not dest.with_suffix('.npz').exists():swap(op,dest,t,source,tail)
        fits=list((base/'fits').glob('*.npz'))
        assert len(fits)==72
        files=fits+list((base/'fits').glob('*.csv'))
        (base/'sealed.json').write_text(json.dumps({str(p.relative_to(base)):grade.digest(p) for p in sorted(files)},indent=2))
    print('sealed swaps 72',flush=True)
    grade.run_grade(base,'fresh')
    bundle('swaps')
if __name__=='__main__':run()

