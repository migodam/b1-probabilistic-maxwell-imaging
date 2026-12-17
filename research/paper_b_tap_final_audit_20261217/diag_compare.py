"""Post-design E1 controls. Distinguish alternate vs aligned from reversing every diagonal.
Also keep the line source fixed at s=0 on the identical three aligned meshes.
"""
import gapfield as g
from multiprocessing import get_context
import argparse
def control_mesh(tag,n):
    ns=int(tag[1:3]);width=(ns-6)//4
    aligned=tag.startswith('D')
    m,B,w=g.eq.make(n,10,ns,width,aligned)
    if not aligned:
        B=g.eq.gap(m,n,ns,width,w,g.SPAN)
    # The optional RT0 patch is performed in the main study. Use NaN here.
    return (10,ns,width),m,B,w,None
def initialize():
    g.setup();g.mesh=control_mesh
def control(job):
    info=g.run(job)
    if info.startswith('skip'):return info
    p=g.ROOT/'fields'/('%s_%s_%s.npz'%job)
    import numpy as np,json
    meta=json.loads(info)
    meta['span_mm']=0. if job[0].startswith('D') else g.SPAN*g.LAMBDA_MM
    meta['control']='aligned_line' if job[0].startswith('D') else 'checkerboard_band'
    with np.load(p) as y:data=dict(y)
    data.update(meta=json.dumps(meta))
    tmp=p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data);tmp.replace(p)
    return (job,meta['sec'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    g.mirror();g.setup();g.eq.crosslib()
    jobs=[(prefix+str(n)+'r',s,f) for n in (22,18,14) for prefix in ('C','D') for s in ('S1','S2') for f in g.MHZ]
    with get_context('spawn').Pool(args.workers,initializer=initialize) as pool:
        for x in pool.imap_unordered(control,jobs):print(x,flush=True)
