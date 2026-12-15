"""Extra runs. Selection uses only E training residual and a precommitted threshold."""
from fit import *
from csv import DictReader
CONDITIONS=(('S2','ref8'),('S2','lot8'),('S1','tol50'),('S2','tol50'),('S1','fine'),('S2','fine'))
def packet(arm,env):
    if env=='lot8':path=DATA/'lots/legal.npz'
    elif env=='ref8':path=ins.runpath(arm,'main','confirm')
    else:path=ins.runpath(arm,env,'new')
    return {'y':np.load(path)['y']}
def run():
    dest=DATA/'lots'
    dest.mkdir(exist_ok=True)
    rows=[];costs=[]
    for arm,env in CONDITIONS:
        if env=='lot8' and not (DATA/'lots/legal.npz').is_file():
            raise FileNotFoundError('Generate all held-out assembly observations first.')
        st=d.clock()
        models,cfg=inv.build(arm)
        u,s=split(np.load(DATA/f'sphere_{arm}.npz')['matrix'])
        raw=packet(arm,env)
        costs.append(dict(arm=arm,env=env,**d.runtime(st)))
        for j in range(8):
            for m in ('E','S'):
                fit(arm,models,cfg,raw,j,env,m,u,s)
                fitfile=fitpath(arm,env,m,j)
                if np.load(fitfile)['stop']=='limit':fit(arm,models,cfg,raw,j,env,m,u,s,True)
            if env in ('ref8','lot8'):
                # Separate selector pass with training residual only.
                train=np.load(fitpath(arm,env,'E',j))['raw']
                rms=np.linalg.norm(train)/40
                select='S' if rms>1.25 else 'E'
                rows.append(dict(arm=arm,env=env,j=j+1,white_rms=rms,chosen=select))
        del models
    d.table(dest/'decisions.csv',rows)
    d.table(dest/'load.csv',costs)
if __name__=='__main__':run()
