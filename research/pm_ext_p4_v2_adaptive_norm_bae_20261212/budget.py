"""Fixed-resolution counterfactuals. Uses mid-grid endpoints and training packets only."""
from refine import run_pass,decide
from image_run import *
from engine import public
def fixed(j,key,tr):
    f=j/'image'/f'{key}_{tr}_fixed23.npz'
    if f.exists():
        print('SAVED',f.relative_to(OUT),flush=True);return
    p=public(j/'image'/f'{key}_{tr}_mid.npz')
    y=public(j/'legal'/(key+'.npz'));nom=public(j/'legal/design12.npz')['gamma']
    g,wt=(nom[:4],None) if tr=='base' else (y['gamma'],y['weights'])
    switch,meta=decide('adapt',p,y['y'])
    if p['reused']:
        assert tr=='auto' and np.array_equal(g,nom[:4]) and np.all(wt==1)
        z=dict(public(j/'image'/f'{key}_base_fixed23.npz'),reused=True,saved=True)
    elif switch and j==OUT:
        z=dict(public(j/'refine'/f'{key}_{tr}_adapt.npz'),saved=True,discrepancy=True)
        assert z['trigger']
    else:
        z=run_pass(j,p,12,'coded',y['y'],g,nom,float(y['sigma']),'fixed23',wt)
    assert z['x'].shape==(23,)*3 and z['discrepancy']==switch
    print('grid',key,tr,int(switch),int(z['saved']),round(float(z['train_rms']),4),flush=True)
    save(f,**z)
if __name__=='__main__':
    hardware()
    for i in range(36):
        for tr in ('base','auto'):fixed(OUT,f'c{i:03d}',tr)
