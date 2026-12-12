"""Band B adds 3.15 GHz for dual-echo matching. No imaging specimens."""
from match import *
BAND=(2.7,3.,3.15)
def main():
    f=BAND[-1]
    rows=[]
    for name,g in designs().items():
        if clearance(g)<.0001:continue
        d=SCR/'search'/name/f'{f}.npz'
        d.parent.mkdir(exist_ok=True,parents=True)
        t=clock()
        save(name,f,'main',[5,6],g,True)
        if name=='original':goal=echo(*calibrate(name,f),impedance(initial,f),f)
        if not d.exists():
            s=project_set(name,f,goal,56,120615,g)
            np.savez(d,**s)
        else:s=dict(np.load(d))
        row=dict(name=name,f=f,goal0=goal[0],goal1=goal[1],tries=56,success=len(s['x']),power=db(s['norm']/6),
                 material=min(s['scores'][:,0]) if len(s['x']) else None,
                 held=min(s['scores'][:,1]) if len(s['x']) else None,**runtime(t))
        rows.append(row)
        print(row,flush=True)
        table(DATA/'bandB.csv',rows)
    cache_stats()
if __name__=='__main__':main()
