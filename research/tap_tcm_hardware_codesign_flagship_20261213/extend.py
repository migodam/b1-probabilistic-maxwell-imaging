"""Post-hoc budget check. Same estimator, from zero, selected by online stop reason."""
import numpy as np
import design as d,invert as v,instrument as ins
def run():
    target=d.DATA/'continuation'
    target.mkdir(exist_ok=True)
    for group in sorted((d.DATA/'fits').glob('*_new_primary_*')):
        arm,env,cohort,loss,cal=group.name.split('_')
        c=None
        for p in sorted(group.glob('??.npz')):
            dst=target/(group.name+'_'+p.name)
            if str(np.load(p)['stop'])!='limit' or dst.exists():continue
            if c is None:m,c=v.build(arm,env,cal)
            packet=dict(np.load(ins.runpath(arm,env,cohort)))
            st=d.clock()
            problem=v.Raw(m,c,packet,int(p.stem)-1,cal,arm)
            sol=v.solve(problem,loss,144)
            np.savez_compressed(dst,**sol,**d.runtime(st))
            print(dst.name,len(sol['hist']),sol['stop'],flush=True)
def assess():
    import acquire,score
    rows=[];ref=acquire.truth('new')[0]
    for p in sorted((d.DATA/'continuation').glob('*.npz')):
        tag,k=p.stem.rsplit('_',1)
        q=np.load(d.DATA/'fits'/tag/(k+'.npz'));s=np.load(p)
        x=ref[int(k)-1]
        rows.append(dict(group=tag,n=k,stop=str(s['stop']),calls=len(s['hist']),obj48=float(q['cost']),obj144=float(s['cost']),
            rel48=score.extent(q['x'].reshape([8]*3),x)['rel'],rel144=score.extent(s['x'].reshape([8]*3),x)['rel'],sec=float(s['sec']),cpu=float(s['cpu']),MiB=float(s['MiB'])))
    if rows:d.table(d.DATA/'continuation.csv',rows)
if __name__=='__main__':run();assess()
