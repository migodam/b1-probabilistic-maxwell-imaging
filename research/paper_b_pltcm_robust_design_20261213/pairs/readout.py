"""Isolate the readout difference between this round and the parent's original S1/S2 plans."""
from verify import *
def readout():
    t=d.clock();Z=np.load(D/'cross.npz')['Z'];rows=[]
    for r,z in zip(read('cross.csv'),Z):
        arm=r['receiver']
        if arm not in ('S1','S2') or r['source'] not in ('odd',arm):continue
        b=json.loads((ROOT.parent/'data'/'high'/arm/'plan.json').read_text())
        ds=[]
        for f,(zp,zm,dz) in zip(h.FS,z):
            conf=b[str(f)];codes=np.asarray(conf['codes'],int)
            w=np.asarray(conf['weights'])
            assert len(w)==20 and abs(w.sum()-20)<1.e-6 and not any(conf['route'])
            l,ix=h.states(f,codes)
            ip=h.drive(zp,l,ix)[1];im=h.drive(zm,l,ix)[1]
            delta=h.upper(.5*im.transpose(0,2,1)@dz@ip)
            assert la.norm(delta-(direct(zp,f,codes)-direct(zm,f,codes)))<1.e-10
            ds.append(la.norm(delta*np.sqrt(w)[:,None])**2)
        d1=np.sqrt(sum(ds))/h.SIG
        assert d1<float(r['d_oracle'])+1.e-7
        rows.append(dict(row_id=r['row_id'],arm=arm,n=r['n'],source=r['source'],dim=r['dim'],
                         parent_plan=r['d_plan'],B1_plan=d1,d_oracle=r['d_oracle']))
    d.table(D/'readout.csv',rows)
    d.dump(D/'readout_cost.json',d.runtime(t))
if __name__=='__main__':readout()

