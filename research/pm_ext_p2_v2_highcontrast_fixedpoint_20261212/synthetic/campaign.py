"""Run matched arms after the two declared development loops."""
from shapes import *

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--targets',nargs='+',choices=ALL,default=DEV)
    parser.add_argument('--methods',nargs='+',choices=METHODS+SHAPES,default=SHAPES)
    parser.add_argument('--batch',choices=['dev2','dev3'],default='dev2')
    args=parser.parse_args()
    assert set(args.targets)<=set(DEV)
    start=clock()
    grid=Grid()
    x=tensor(np.full(grid.size,.025),t.float32)
    g0=grid.fields(x,4)
    for i in range(4):grid.finite_matrix(i)
    _=box_qp(eye(grid.size),x,x,x)
    grid.fields(tensor((np.linalg.norm(grid.fixtures[0].points,axis=1)<.33)*3.,t.float32),4,force='direct')
    sync()
    init=clock()-start
    print('warmup',init,flush=True)
    out=SYN/args.batch/'runs'
    for target in args.targets:
        for method in args.methods:
            name=out/(target+'_'+method+'.json')
            if name.exists():
                print('preserve',name)
                continue
            cls=ShapeProblem if method in SHAPES else Problem
            prob=cls(grid,target,method)
            sources=('vie.py','search.py','shapes.py','campaign.py','block.py','projected.py','split.py')
            prob.saved.update(init_s=init,source_sha256={p:digest(HERE/p) for p in sources})
            prob.solve(out)
if __name__=='__main__': run()
