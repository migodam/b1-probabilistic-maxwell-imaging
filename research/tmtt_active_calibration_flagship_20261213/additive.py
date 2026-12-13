"""Check the state ladder under its own assumptions and under a distributed error box."""
from sources import *
def run():
    rows=[]
    for key in MEASURED:
        z=np.load(O/'external'/(key+'.npz'));idx=z['ids'];truth=cy(z['reciprocal'][idx])
        g=.58;I=np.eye(2);D=np.diag([.02,-.02])
        loads=g*np.stack([0*I,I,2*I,I+D,I-D])
        y=truth+loads[:,None]
        a=cy(np.linalg.inv(y)+(.12+.07j)*I)
        b=cascade_s(z['feed'],cy(y))
        rng=np.random.default_rng(131286)
        eps=sym((rng.normal(size=a.shape)+1j*rng.normal(size=a.shape))/np.sqrt(2))
        for model,clean in [('series',a),('coupled',b)]:
            for sigma in [0.,SIGMA]:
                data=clean+sigma*eps
                for k in [[0,1],[0,1,2],[0,3,4,2]]:
                    t=tick();p=np.stack([calibrate('additive',waves=w,g=g)['y'] for w in data[k].transpose(1,0,2,3)])
                    dt=tick()-t;e=100*rel(p,truth)
                    rows.append(dict(key=key,front=model,sigma=sigma,states=len(k),median=np.median(e),peak=e.max(),cpu=dt[1],wall=dt[0]))
                    save(O/'additive'/f'{key}_{model}_{sigma}_{len(k)}.npz',wave=data[k],y=p)
    wcsv('additive.csv',rows)
if __name__=='__main__':run()
