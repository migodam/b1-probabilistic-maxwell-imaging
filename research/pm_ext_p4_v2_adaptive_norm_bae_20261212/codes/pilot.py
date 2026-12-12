"""Run the original free reciprocal P4 inverse on the current input only."""
from paths import (np, OUT, N, lm, UPPER, matrix, ACTIVE, _canonical, write_npz, perf_counter,
                   process_time)


def fit(b, g, y, sigma, method):
    times = perf_counter(), process_time()
    center = b[UPPER]
    warm, meta = lm(center,g,y,sigma,center,4/.06**2,'L2',10)
    elapsed = perf_counter()-times[0]
    x, row = lm(center,g,y,sigma,warm,1/.06**2,method,60)
    s, _, _, _ = _canonical(matrix(x),b,ACTIVE)
    return dict(s=s,seconds=perf_counter()-times[0],cpu=process_time()-times[1],
                nfev=row['nfev'],stop=row['stop'],warm_nfev=meta['nfev'],warm_seconds=elapsed)


def refit(design, gamma, y, sigma, methods):
    rows = [fit(b,g,v,sigma,m) for b,g,v in zip(design['background_s'],gamma,y) for m in methods]
    shape = (4,len(methods))
    return {key:np.array([r[key] for r in rows]).reshape(*shape,*np.shape(rows[0][key])) for key in rows[0]}


def main():
    with np.load(OUT/'legal'/'design.npz') as d:
        config = dict(d)
    for i in range(N):
        file = f'{i:03d}.npz'
        path = OUT/'pilot'/file
        if not path.exists():
            with np.load(OUT/'legal'/file) as d:
                pilot = refit(config,config['gamma'],d['y'],float(d['sigma']),('L2','Student'))
            write_npz(path,**pilot)
            print('pilot written',file,flush=True)


if __name__=='__main__':
    main()
