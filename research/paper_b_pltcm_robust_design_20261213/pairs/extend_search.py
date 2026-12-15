"""Restart every 64-cell case with six times as many tangent iterations, retaining the originals."""
from search import *
def main():
    rows=[];logs=[];u=[];t=d.clock()
    ends=np.load(D/'endpoints.npz')
    for arm in ARMS:
        p=Problem(arm)
        for key in ('odd','dark','r1','r2'):
            i=np.flatnonzero((ends['arm']==arm)&(ends['dim']==64)&(ends['start']==key))
            assert len(i)==1
            i=int(i[0])
            old=ends['d'][i]
            row,log,v=optimise(p,np.eye(DIM),ends['u0'][i],key,budget=144)
            row.update(d_24=old,err_24=(log[24]['distance'] if len(log)>24 else row['d_plan'])-old)
            assert abs(row['err_24'])<1e-8
            print(arm,key,old,row['d_plan'],row['stop'],row['calls'],flush=True)
            rows.append(row);logs.extend(log);u.append(v)
    d.table(D/'extended.csv',rows);d.table(D/'extended_trace.csv',logs)
    np.savez_compressed(D/'extended.npz',u=np.array(u))
    d.dump(D/'extended_cost.json',d.runtime(t))
if __name__=='__main__':main()

