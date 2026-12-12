"""Anonymous detector. Legal waves, nominal design and same-input pilots only."""
from paths import (np, OUT, N, ACTIVE, FIT_FREQS, UPPER, coded, load_states, upper, matrix, weights,
                   write_npz, write_json, perf_counter, process_time)
from pilot import refit
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp
from datetime import datetime, timezone

ALPHA = .025
LIMIT = np.log(24/ALPHA)
PORT = np.repeat(np.arange(12),2)
OFFSET = np.tile([1,2],12)
ROW = np.arange(24)
RIDGE = 1/.06**2


def variants(codes):
    """Column 0 is nominal. Columns 1..24 each change one contact at one code."""
    table = np.repeat(codes[:,None,:],25,axis=1)
    table[:,ROW+1,PORT] = (codes[:,PORT]+OFFSET)%3
    assert np.all(np.count_nonzero(table[:,1:]!=table[:,:1], axis=-1)==1)
    gamma = np.array([load_states(table.reshape(-1,12),f) for f in FIT_FREQS])
    return table, gamma.reshape(4,24,25,12)


def local_evidence(s, blank, g, y, sigma, choices):
    """One retained-code Gaussian update about a common Student pilot.

    Complex upper coordinates have independent real and imaginary prior variance
    0.06². J and retained residual are normalized by per-real-component noise.
    The inverse Hermitian precision gives the covariance in each real component.
    """
    wave,j = coded(s,g,derivative=True)
    residual = (upper(y-wave)/sigma).ravel()
    j = j/sigma
    x = s[UPPER]
    w = np.minimum(1., weights(residual,'Student')[1])
    a = (j.conj().T*w)
    total = a@j + RIDGE*np.eye(136)
    rhs = a@residual+RIDGE*(blank[UPPER]-x)
    nll = np.zeros((24,25))
    for i in range(24):
        ix = slice(i*10,i*10+10)
        normal = total-a[:,ix]@j[ix]
        b = rhs-a[:,ix]@residual[ix]
        L, low = cho_factor(normal, lower=True, check_finite=False)
        dx = cho_solve((L,low), b, check_finite=False)
        pred, dh = coded(matrix(x+dx),choices[i],derivative=True)
        r = upper(y[i]-pred)/sigma
        # A = L L*, so K A^-1 K* = (L^-1 K*)* (L^-1 K*).
        whiten = solve_triangular(L, dh.conj().T/sigma, lower=True, check_finite=False)
        blocks = whiten.T.reshape(25,10,136)
        C = np.eye(10) + blocks.conj()@blocks.transpose(0,2,1)
        sol = np.linalg.solve(C,r[...,None])[...,0]
        nll[i] = .5*np.einsum('ai,ai->a',r.conj(),sol).real+np.linalg.slogdet(C)[1]
    return nll[:,:1]-nll


def scan(pilot, design, current_gamma, y, sigma, table, choices):
    by_freq = np.array([local_evidence(s,b,g,v,sigma,q) for s,b,g,v,q in zip(
        pilot,design['background_s'],current_gamma,y,choices)])
    llr = by_freq.sum(axis=0)[:,1:]
    score = logsumexp(llr,axis=1)-np.log(24)
    hit = score > LIMIT
    alt = llr.argmax(axis=1)
    corrected = design['codes'].copy()
    corrected[hit] = table[ROW,alt+1][hit]
    gamma = np.array([load_states(corrected,f) for f in FIT_FREQS])
    scores = np.zeros((24,12,3))
    scores[ROW[:,None],PORT[None,:],table[:,ROW+1,PORT]] = llr
    assert np.all(scores[ROW[:,None],np.arange(12)[None,:],design['codes']]==0.)
    return dict(score=score,scores=scores,decision=hit,code=corrected,gamma=gamma,by_freq=by_freq)


def one(design, name, table, choices):
    tic, cpu = perf_counter(),process_time()
    with np.load(OUT/'legal'/name) as d:
        y, sigma = d['y'],float(d['sigma'])
    with np.load(OUT/'pilot'/name) as d:
        seed = dict(d)
    pilot = seed['s'][:,1]
    first = scan(pilot,design,design['gamma'],y,sigma,table,choices)
    second = first
    scans = 1
    jobs = {}
    if first['decision'].any():
        stage = refit(design,first['gamma'],y,sigma,('Student',))
        second = scan(stage['s'][:,0],design,first['gamma'],y,sigma,table,choices)
        scans = 2
        jobs['refine'] = stage
    elapsed, cpu_elapsed = perf_counter()-tic, process_time()-cpu
    if second['decision'].any():
        final = refit(design,second['gamma'],y,sigma,('L2',))
        jobs['corrected'] = final
        estimate = final['s'][:,0]
    else:
        np.testing.assert_array_equal(second['code'],design['codes'])
        np.testing.assert_allclose(second['gamma'],design['gamma'],rtol=0,atol=2e-15)
        second['gamma']=design['gamma'].copy()
        estimate = seed['s'][:,0]
    networks = np.stack([seed['s'][:,0],seed['s'][:,1],estimate])
    held = np.array([[coded(s,h) for s,h in zip(ss,design['new_gamma'])] for ss in networks])
    extra = {f'{step}_{k}':v[:,0] for step,entry in jobs.items() for k,v in entry.items()}
    if not all(np.isfinite(v).all() for v in [held, networks, *second.values(),*first.values()]):
        raise ArithmeticError('nonfinite evidence or waves')
    output = dict(**second,weights=np.ones((4,24)),threshold=LIMIT,rounds=scans,
                  initial_score=first['score'],initial_scores=first['scores'],
                  initial_decision=first['decision'],initial_code=first['code'],
                  network=networks,held=held,pilot_seconds=seed['seconds'].sum(axis=0),
                  pilot_cpu=seed['cpu'].sum(axis=0),pilot_stop=seed['stop'],
                  detector_seconds=elapsed,detector_cpu=cpu_elapsed,
                  additional_seconds=perf_counter()-tic,additional_cpu=process_time()-cpu,**extra)
    write_npz(OUT/'pred'/name, **output)


def main():
    start = perf_counter()
    with np.load(OUT/'legal'/'design.npz') as d:
        design = dict(d)
    table,choices = variants(design['codes'])
    assert np.array_equal(design['gamma'],choices[:,:,0])
    files = []
    for i in range(N):
        name = f'{i:03d}.npz'
        path = OUT/'pred'/name
        if not path.exists():
            one(design,name,table,choices)
        with np.load(path) as d:
            assert d['gamma'].shape==(4,24,12) and d['weights'].shape==(4,24)
            assert d['held'].shape==(3,4,24,4,4) and np.isfinite(d['held']).all()
        files.append(name)
        print(f'{i+1:2d}/{N} in {perf_counter()-start:.1f} s',flush=True)
    write_json(OUT/'sealed.json',dict(files=files, finished=datetime.now(timezone.utc).isoformat(),
            elapsed_this_invocation=perf_counter()-start, methods=['L2','Student','adaptive'],
            decision_threshold=LIMIT, alpha=ALPHA))


if __name__=='__main__':
    main()
