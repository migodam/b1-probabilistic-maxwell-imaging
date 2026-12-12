"""Post-seal conditional diagnostics. Uses direct deletion, independently of scan code."""
from paths import (np, OUT, HERE, json, coded, upper, matrix, UPPER, weights, writer,
                   write_json, perf_counter, FIT_FREQS, load_states)
from score_detector import check
from scipy.special import logsumexp
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2

Q = 2048
LIMIT = np.log(24/.025)


def likelihood(y,mu,invC,logdet):
    """Q samples x four frequencies x 10 complex waves, versus 25 hypotheses."""
    out = np.zeros((len(y),25))
    for f in range(4):
        e = y[:,f:f+1,:] - mu[f][None,:,:]
        sol = (invC[f]@e.transpose(1,2,0)).transpose(2,0,1)
        out += .5*(e.conj()*sol).real.sum(axis=-1)+logdet[f]
    return out[:,0:1]-out[:,1:]


def simulate(cov, mu, idx, rng):
    logdet = np.linalg.slogdet(cov)[1]
    invC = np.linalg.inv(cov)
    sims = rng.standard_normal((Q,4,10))+1j*rng.standard_normal((Q,4,10))
    out = {}
    for model,name in ((0,'null'),(idx,'true')):
        L = np.linalg.cholesky(cov[:,model])
        sample = mu[:,model]+(L@sims.transpose(1,2,0)).transpose(2,0,1)
        llr = likelihood(sample,mu,invC,logdet)
        mixture = logsumexp(llr,axis=1)-np.log(24)
        out[f'{name}_hits'] = int(np.sum(mixture>LIMIT))
        out[f'{name}_rate'] = np.mean(mixture>LIMIT)
        out[f'{name}_q05'],out[f'{name}_q50'],out[f'{name}_q95'] = np.percentile(mixture,[5,50,95])
    return out


def local(s,blank,g,y,sigma,code):
    """Directly retain 23 codes. Candidate 0 is nominal, then contact-major alternate states."""
    choices = np.repeat(code[:,None,:],25,axis=1)
    a = np.repeat(np.arange(12),2)
    b = np.arange(24)+1
    choices[:,b,a] = (code[:,a]+np.tile([1,2],12))%3
    means = np.empty((24,4,25,10),complex)
    covs = np.empty((24,4,25,10,10),complex)
    lam = (1/.06)**2
    for f,freq in enumerate(FIT_FREQS):
        pred, J = coded(s[f],g[f],derivative=True)
        u = s[f][UPPER]
        scale = (upper(y[f]-pred)/sigma).ravel()
        j = (J/sigma).reshape(24,10,136)
        block_w = np.minimum(weights(scale,'Student')[1],1.).reshape(24,10)
        for c in range(24):
            keep = np.arange(24)!=c
            j0=j[keep].reshape(230,136)
            p=j0.conj().T*block_w[keep].ravel()
            H=p@j0+lam*np.eye(136)
            b0=p@scale.reshape(24,10)[keep].ravel()+lam*(blank[f][UPPER]-u)
            fact=cho_factor(H,check_finite=False)
            estimate = matrix(u+cho_solve(fact,b0,check_finite=False))
            wave, dh = coded(estimate,load_states(choices[c],freq),derivative=True)
            means[c,f] = upper(wave)/sigma
            r = cho_solve(fact,dh.conj().T/sigma,check_finite=False).T.reshape(25,10,136)
            covs[c,f] = np.eye(10)+(dh/sigma).reshape(25,10,136)@r.transpose(0,2,1)
    return means, covs, choices


def main():
    start=perf_counter()
    check()
    tags = json.loads((OUT/'offline'/'labels.json').read_text())
    with np.load(OUT/'legal'/'design.npz') as d:
        blank,code = d['background_s'],d['codes']
    scores, draws, checks = [],[],[]
    low,high = chi2.ppf([.025,.975],80)
    for t in tags:
        i=t['i']
        if t['mode']!='parent':
            continue
        name=f'{i:03d}.npz'
        with np.load(OUT/'offline'/name) as d:
            actual, order, delta = d['code'],d['order'],d['delta']
        with np.load(OUT/'legal'/name) as d:
            y,sigma = d['y'],float(d['sigma'])
        with np.load(OUT/'pred'/name) as d:
            p=dict(d)
        with np.load(OUT/'pilot'/name) as d:
            pilot=d['s'][:,1]
        if p['rounds']==2:
            pilot=p['refine_s']
        g=np.array([load_states(p['initial_code'],f) for f in FIT_FREQS])
        mu,cov,choices=local(pilot,blank,g,y,sigma,code)
        for c in range(24):
            idx=int(np.flatnonzero((choices[c]==actual[c]).all(axis=1))[0])
            y0=upper(y[:,c])/sigma
            err=y0[:,None,:]-mu[c]
            z=np.linalg.solve(cov[c],err[...,None])[...,0]
            q=(err.conj()*z).real.sum(axis=(0,2))
            nll=.5*q+np.linalg.slogdet(cov[c])[1].sum(axis=0)
            llr=nll[0]-nll[1:]
            checks.append(float(np.max(abs(llr-p['by_freq'][:,:,1:].sum(axis=0)[c]))))
            margin=logsumexp(llr)-np.log(24)
            hit=int(margin>LIMIT)
            assert hit==int(p['decision'][c])
            truth=bool(idx)
            shift=mu[c,:,idx]-mu[c,:,0]
            size=np.linalg.norm(shift)
            effective=np.sqrt(max(0.,np.vdot(shift,
                      np.linalg.solve(cov[c,:,0],shift[...,None])[...,0]).real))
            shared=dict(i=i,target=t['target'],k=t['k'],c=c,position=0 if not truth else
                        1+int(np.flatnonzero(order==c)[0]),fault=int(truth),hit=hit,
                        score=margin,nis_true=q[idx],in95=int(low<=q[idx]<=high),
                        raw_snr=np.linalg.norm(upper(delta[:,c]))/sigma,model_snr=size,
                        projected_snr=effective)
            scores.append(dict(**shared,
                      logbf_true=llr[idx-1] if truth else '',
                      rank_true=1+int(np.count_nonzero(llr>llr[idx-1])) if truth else '',
                      support_given_fault=np.exp(llr[idx-1]-logsumexp(llr)) if truth else ''))
            if truth and (t['k']==shared['position'] or not hit):
                rng=np.random.default_rng(261212811+i*24+c)
                draws.append(dict(**shared,reps=Q,**simulate(cov[c],mu[c],idx,rng)))
        print(f'{i:03d} checked',flush=True)
    assert max(checks)<1e-6
    writer(HERE/'calibration.csv',scores)
    writer(HERE/'conditional_power.csv',draws)
    report=dict(max_abs_candidate_logbf_difference=max(checks), elapsed=perf_counter()-start,
                nominal_95_interval=[low,high])
    for key,flag in [('nominal',0),('fault',1)]:
        sub=[r for r in scores if r['fault']==flag]
        report[key]=dict(n=len(sub),mean_nis=float(np.mean([r['nis_true'] for r in sub])),
                         coverage95=float(np.mean([r['in95'] for r in sub])))
    print(report)
    write_json(HERE/'diagnostics.json',report)


if __name__=='__main__':
    main()
