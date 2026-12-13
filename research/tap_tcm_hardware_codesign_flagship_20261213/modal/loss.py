"""Change detector when the switching loss is frozen but source 50 Ω is not."""
from aggregate import *
def run():
    start=d.clock()
    diagnostics=[]
    for arm in ARMS:
        rows={tag:[] for tag in ('physical','freeze_branch','const3','lossless_branch','frozen_R')}
        for f in h.FS:
            l,ix,w,g=h.config(arm,f)
            with np.load(paths(arm,f)[0]) as z0:
                z,e,q=z0['z'],z0['e'],complex(z0['q'])
            receive=np.eye(12)[ix].sum(1)*50.
            branch=l.real-receive
            tests=dict(physical=l,freeze_branch=receive+branch[0]+1j*l.imag,
                       const3=receive+3+1j*l.imag,lossless_branch=receive+1j*l.imag,
                       frozen_R=l[0].real+1j*l.imag)
            for key,load in tests.items():
                _,ii=h.drive(z,load,ix)
                J=d.jac(e,ii*g,q)
                rows[key].append(scaled(J,w,h.SIG))
        full=np.vstack(rows['physical'])
        for key,stack in rows.items():
            A=np.vstack(stack);s=la.svdvals(A);o=la.svdvals(proj(A)[0])
            diagnostics.append(dict(arm=arm,model=key,r=asrank(s),ro=asrank(o),Jerr=rel(A,full),
                                leads=s[0]**2/(s@s),first=s[0]))
            if key=='frozen_R':
                with np.load(DATA/f'{arm}_spectrum.npz') as stored:
                    assert rel(s,stored['cut_fixedR'])<1.e-8
    d.table(DATA/'loss.csv',diagnostics);d.dump(DATA/'loss_time.json',d.runtime(start))
if __name__=='__main__':run()

