"""Post hoc 7.25 GHz witness for the first measured source, trained CIE-I endpoint."""
from physics import *
from evaluate import EVID,csvwrite
from masked import reference
from scipy.linalg import eigvals
def assess(t):
    with np.load(OUT/t/'CIE-I/sealed.npz') as z:x=z['chi'].ravel()[z['idx']]
    with np.load(OUT/t/'input/7250.npz') as z:b=S(f=7250,**dict(z))
    keys,_=load_fit(t)
    key=np.unique(keys[keys[:,0]==b.f,1:3],axis=0)[0]
    _,_,d=reference(b)
    h=b.h[b.mask[:,0]]/b.scale
    correction=1j*d*(h.T@h)
    ratio=norm(correction)/norm(b.g)
    xc=x.repeat(3)[:,None]
    rows=[]; spec={}
    for name,g in [('open',b.g),('PS-CIE-I',b.g-correction)]:
        tick=time.perf_counter();cpu=time.process_time()
        a=xc/(1+6*xc)*(g+6*I)
        spectrum=eigvals(a,overwrite_a=True,check_finite=False)
        spec[name]=spectrum
        row=dict(target=t,material='CIE-I',reference=name,frequency=b.f,source_az=key[0],
                 source_polar=key[1],measured_rows=len(h),d=d if name!='open' else 0.,
                 correction_over_G_fro=ratio if name!='open' else 0.,
                 rho_CIE6=float(abs(spectrum).max()),cpu=time.process_time()-cpu,
                 wall=time.perf_counter()-tick)
        print(row,flush=True); rows.append(row)
    np.savez_compressed(EVID/f'{t}_masked_spectrum.npz',**spec)
    return rows
if __name__=='__main__':
    EVID.mkdir(exist_ok=True)
    csvwrite('masked_spectrum.csv',[r for t in TARGETS for r in assess(t)])
