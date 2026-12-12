"""Post-hoc isolated finite strip mesh probe, no material or target fitting."""
from common import *
from pmchwt import sphere

def main():
    clock=Cost()
    u,_=sphere(7)
    xyz=.075*u
    cases=[(10,1),(14,2),(18,3),(22,4),(26,5),(30,6),(34,7),(38,8)]
    cases+= [(n,4) for n in (10,14,18,26,30,34,38)]
    cases+= [(22,w) for w in (1,2,3,5,6,7,8)]
    entries=[]
    fields={}
    for high in (False,True):
        for n,w in (cases[1:4] if high else cases):
            m,b,_=engine.structure(CFG['g'],ns=n,width=w,kind='single')
            z=rwg.impedance(m,K,order=9 if high else 6,high=high)+engine.RS*rwg.mass(m)
            a=la.solve(z,b)
            zp=(1/(b.T@a)).item()
            a*=zp
            e=rwg.field(m,K,xyz).reshape(len(u)*3,-1)@a
            gamma=(zp-50+1j*TUNE)/(zp+50+1j*TUNE)
            tag=f'n{n}_w{w}'+('_hi' if high else '')
            fields[tag]=e
            entries.append(dict(tag=tag,n=n,width=w,unknowns=len(z),high=int(high),R=zp.real,X=zp.imag,
                                gamma_r=gamma.real,gamma_i=gamma.imag,Erms=RMS(e),sym=REL(z,z.T)))
    for r in entries:
        ref=r['tag'][:-3] if r['high'] else 'n38_w8'
        baseline=next(q for q in entries if q['tag']==ref)
        r.update(reference=ref,delta_Z=np.hypot(r['R']-baseline['R'],r['X']-baseline['X']),
                 delta_gamma=np.hypot(r['gamma_r']-baseline['gamma_r'],r['gamma_i']-baseline['gamma_i']),
                 delta_E=REL(fields[r['tag']],fields[ref]))
    table(DATA/'strip.csv',entries)
    np.savez_compressed(DATA/'strip.npz',**fields)
    dump(DATA/'strip_cost.json',clock.read())
if __name__=='__main__': main()
