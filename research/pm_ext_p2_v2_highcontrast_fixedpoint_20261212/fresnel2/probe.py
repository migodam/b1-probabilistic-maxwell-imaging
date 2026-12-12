"""Development PP-only probe, including cross-source support and mass statistics."""
from campaign import *
def verify(step):
    manifest=json.loads((HERE/(step+'.json')).read_text())
    for key,h in manifest.items():assert digest(HERE/key)==h,key
    return manifest
def profile(x):
    x=host(x)
    m=x[x>0].astype(float)
    if not len(m):return {}
    w=np.sort(m)
    pct=np.interp([.5,.75,.85,.9,.95,.99],np.cumsum(w)/w.sum(),w)
    return dict(nonzero=len(m),maximum=float(m.max()),weighted_quantile=pct.tolist(),
                mass=float(m.sum()),power=float(m@m),M2_M1=float(m@m/m.sum()),
                M3_M2=float(m**2@m/(m@m)),top10=float(w[-10:].sum()/w.sum()))
class Profile(Run):
    def lm(self,b,x,arm,steps,deadline):
        self.tones=b
        return super().lm(b,x,arm,steps,deadline)
    def audit(self,blocks,x,prev,tag,penalty,deadline,linear,**kw):
        st=super().audit(blocks,x,prev,tag,penalty,deadline,linear,**kw)
        if st is not None and blocks[0].n==24:
            info=profile(x)
            info.update(id=self.history[-1]['id'],step=kw.get('step',0))
            self.profile.append(info)
            print('mass',info,flush=True)
        return st
def probe():
    verify('probe')
    for t in TARGETS:
        p=HERE/'probe'/t
        p.mkdir(exist_ok=True,parents=True)
        r=Profile(t,'Port-Cayley',Settings(fine=6,budget=115.))
        r.profile=[]
        s=r.optimize()
        r.finish(p,s)
        save_json(p/'mass.json',r.profile)
        seal(p,'fit_seal',['sealed.npz','receipt.json','residuals.json','mass.json'])
        del r
        gc.collect();cp.get_default_memory_pool().free_all_blocks()
    zip_file('probe_done',[HERE/'probe'])
if __name__=='__main__':probe()
