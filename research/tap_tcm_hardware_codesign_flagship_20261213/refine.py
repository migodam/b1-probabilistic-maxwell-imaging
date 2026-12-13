import screen as s, numpy as np
from screen import d,h,model
def more():
    rng=np.random.default_rng(6121305)
    out={}
    for i in range(320):
        ang=rng.choice([-1,1],4)*rng.uniform(0,(i%6+1)*2.,4)
        b=np.full(8,.238);br=np.full(8,.118);bt=np.zeros(8)
        m=rng.choice(8,1+(i%4),replace=False)
        b[m]=rng.uniform(.145,.19,len(m));br[m]=rng.uniform(.048,.109,len(m));bt[m]=rng.uniform(-45,45,len(m))
        g=d.array_geo(r=rng.uniform(.214,.249,4),z=rng.uniform(-.016,.016,4),tilt=ang,b=b,br=br,bt=bt,bz=rng.uniform(-.038,.038,8))
        if i%3:g['roof']=-.003*(1+i%4)
        if d.clearance(g)>.008:out['B%03d'%i]=g
        if len(out)>=32:break
    return out
def run():
    gs=more()
    d.dump(d.DATA/'auxiliary.json',gs)
    print('count',len(gs))
    f=3.5
    p1,_,_=s.probe(model.model('S1',f,5),f)
    rows=[]
    for name,g in gs.items():
        a=model.model(name,f,5,'main',g)
        p,zb,e=s.probe(a,f)
        ps=h.powers(a[0],zb,f,h.CODES,np.arange(len(h.CODES))%16,h.GAIN)
        ctr,r=s.hull([p1,p,ps])
        jj=d.real(d.jac(e,h.drive(zb,*h.states(f,d.CODES))[1],a[-1]))/h.SIG*.1*125**.5
        ss=d.la.svdvals(jj)
        row=dict(name=name,margin=r,minB=10*np.log10(p[:,1].min()),rank=int(sum(ss>=1)),phi=np.log1p(ss**2).sum(),gap=d.clearance(g),roof=g.get('roof',0))
        print('GATE',row,flush=True);rows.append(row)
        d.table(d.DATA/'auxiliary_gate.csv',rows)
if __name__=='__main__':run()
