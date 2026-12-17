from pb_ops import *
NAMES=('S1','roof_only','xy_only','xy_height','xy_angle','flat_top','S2')
def run(n):
    p=rankpath('ABL',n)
    sv(p,'RWG' if n in LABEL else 'ABL',n,'locked_plan',who='S2')
    z=load(p)
    if 'A' in z:save(p,**{i:v for i,v in z.items() if i not in ['A','B']})
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('spawn').Pool(int(os.environ.get('JOBS','2'))) as pool:pool.map(run,NAMES)
