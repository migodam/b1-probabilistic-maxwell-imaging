"""Optimization development only. No benchmark inputs, candidates or truth."""
from solver import *
import argparse
def candidate(device,i,mix,mode,trials,verbose):
    setup(device)
    d=K/'dev/prefix'/f'{i:04d}.npz'
    if not d.exists():dev([i],device)
    tag=f"m{round(100*mix):03d}_{mode}_{trials}"
    target=K/'dev'/tag/f'{i:04d}.npz'
    if target.exists() and target.with_suffix('.json').exists():return
    with np.load(d) as prefix:
        x=prefix['coarse_x'].ravel()
        feed=prefix['input']
    y,sigma=validation(i)
    assert np.array_equal(feed,frontend(y,'A')[0])
    eng=Fine(feed,sigma,device,create_op(mix))
    print('start development',i,tag,device,flush=True)
    a,r=advance(eng,x,device,trials,mode,points=(3,5,7),verbose=verbose)
    r.update(machine=system(device),i=i,mix=mix,mode=mode,trials=trials)
    write_npz(target,**a);write_json(target.with_suffix('.json'),r)
    print('saved',i,tag,r['seconds'],r['endpoints'][f'n{trials}']['fit'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('backend')
    ap.add_argument('ids')
    ap.add_argument('variants',help='0-fixed,1-scaled etc')
    ap.add_argument('--trials',default=7,type=int)
    ap.add_argument('--verbose',action='store_true')
    ap.add_argument('--fraction',default=.36,type=float)
    a=ap.parse_args()
    start,c=clock(),cpu()
    for i in map(int,a.ids.split(',')):
        for pair in a.variants.split(','):
            mix,mode=pair.split('-')
            assert mode in ('scaled','fixed')
            paced(start,c,a.fraction if a.backend=='mps' else 1.)
            candidate(a.backend,i,float(mix),mode,a.trials,a.verbose)
