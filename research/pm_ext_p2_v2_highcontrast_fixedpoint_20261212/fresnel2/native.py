from probe import *
def run():
    verify('native')
    for t in TARGETS:
        p=OUT/t/'Native'
        if not (p/'fit_seal.json').exists():
            call0=clock()
            log=OUT/('Native_'+t+'.log')
            with log.open('w') as stream:
                r=subprocess.run([sys.executable,'-u','native.py',t],stdout=stream,stderr=subprocess.STDOUT)
            print(t,'completed',clock()-call0,r.returncode,flush=True)
            if r.returncode:raise RuntimeError(log.read_text()[-1000:])
        checkseal(p/'fit_seal.json')
        zip_file('native_'+t,[p,OUT/('Native_'+t+'.log')])
    zip_file('native_done',[OUT/t/'Native' for t in TARGETS]+list(OUT.glob('Native_*.log')))
def one(t):
    p=OUT/t/'Native'
    p.mkdir(exist_ok=True,parents=True)
    if (p/'fit_seal.json').exists():checkseal(p/'fit_seal.json');return
    cfg=dict(hashes=verify('native'),device=environment(),step='native',start=time.time())
    r=Run(t,'Native',Settings())
    stop=r.optimize()
    r.finish(p,stop)
    cfg.update(end=time.time())
    save_json(p/'manifest.json',cfg)
    seal(p,'fit_seal',['manifest.json','sealed.npz','receipt.json','residuals.json'])
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)==1:run()
    else:one(sys.argv[1])
