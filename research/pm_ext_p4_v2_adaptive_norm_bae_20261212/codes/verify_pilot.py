"""Independent same-run timing and replay of every pilot from legal waves only."""
from paths import np, OUT, HERE, N, writer, perf_counter
from pilot import refit


def verify():
    with np.load(OUT/'legal'/'design.npz') as d:
        cfg = dict(d)
    metrics=[]
    for i in range(N):
        name=f'{i:03d}.npz'
        with np.load(OUT/'legal'/name) as d:
            y,sigma=d['y'],float(d['sigma'])
        recur = refit(cfg,cfg['gamma'],y,sigma,('L2','Student'))
        with np.load(OUT/'pilot'/name) as d:
            for j,method in enumerate(['L2','Student']):
                old=d['s'][:,j]
                new=recur['s'][:,j]
                err=np.linalg.norm(new-old)/np.linalg.norm(old)
                stats=dict(i=i,method=method,relative=float(err),
                           warm_nfev=int(recur['warm_nfev'][:,j].sum()),
                           nfev=int(recur['nfev'][:,j].sum()),
                           cap=int((recur['stop'][:,j]=='limit').sum()),
                           seconds=float(recur['seconds'][:,j].sum()),
                           cpu=float(recur['cpu'][:,j].sum()))
                metrics.append(stats)
    writer(HERE/'pilot_replay.csv',metrics)
    print('Maximum pilot replay error',max(r['relative'] for r in metrics))


if __name__=='__main__':
    verify()
