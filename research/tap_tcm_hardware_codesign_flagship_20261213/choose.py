"""Stage 2. Screen by Jacobians and the equal-power feasibility certificate."""
import csv,json
from screen import d,h,np,model,probe,hull
from pathlib import Path
def evaluate(gid,g):
    mats=[];hids=[];radii=[]
    for f in h.FS:
        p1=probe(model.model('S1',f),f)[0]
        a=model.model(gid,f,8,'main',g)
        p,zb,e=probe(a,f)
        ps=h.powers(a[0],zb,f,h.CODES,0 if f==3 else np.arange(len(h.CODES))%16,h.GAIN)
        ctr,r=hull([p1,p,ps]);radii.append(float(r))
        l,ix=h.states(f,d.CODES)
        J=d.jac(e,h.drive(zb,l,ix)[1],a[-1])/h.SIG
        mats.append(J)
        ih=(2*np.sqrt(50)*np.linalg.inv(zb+np.eye(12)*(50+h.tune(f))))[None,:,d.hidden]
        hids.append(d.jac(e,ih,a[-1])/h.SIG)
        del a
    A=d.real(np.vstack(mats));H=d.real(np.vstack(hids))
    s,V=d.la.eigh(A.T@A);s=np.maximum(0,s)**.5
    keep=s*.1*512**.5>=1.
    odd=A.reshape(len(A),-1,8)
    ao=((odd[:,:,:4]-odd[:,:,::-1][:,:,:4])/np.sqrt(2)).reshape(len(A),-1)
    ro=int(np.sum(d.la.svdvals(ao)*.1*np.sqrt(512)>=1))
    phi=np.log1p(s*s*5.12).sum()
    t=np.linalg.norm(H@V[:,keep]/s[keep],ord='fro')
    risk=np.linalg.norm((H@V)/np.sqrt(s*s+4))/np.linalg.norm(H)
    score=phi+4*ro-45*np.log1p(t)-25*np.log(risk)
    return dict(name=gid,margin=min(radii),radii=radii,rank=int(sum(keep)),odd=ro,phi=phi,transfer=t,risk=risk,score=score,roof=g.get('roof',0))
def run():
    aux=json.loads((d.DATA/'auxiliary.json').read_text())
    # Retain the three strongest 3.5 GHz sphere probes with positive calibration margin per batch, roofed variants only.
    rows=[evaluate('S1',d.array_geo())]
    for trial in range(2):
        part=list(csv.DictReader((d.DATA/'auxiliary_gate.csv').open()))[trial*16:(trial+1)*16]
        assert len(part)==16
        pool=[r for r in part if float(r['margin'])>.12 and float(r['roof'])!=0]
        best=sorted(pool,key=lambda r:-float(r['phi']))[:3]
        for row in best:
            name=row['name']
            scored=evaluate(name,aux[name]);print(scored,flush=True);rows.append(scored)
            d.table(d.DATA/'selection.csv',rows)
    cand=sorted([r for r in rows[1:] if r['margin']>.035],key=lambda r:-r['score'])
    d.dump(d.DATA/'order.json',[r['name'] for r in cand])
if __name__=='__main__':run()
