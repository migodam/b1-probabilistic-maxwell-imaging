"""Read only after the full seal. Physical current and *real material* errors."""
from run_a import (OUT,BASE,HERE,fixtures, coded,FIT_FREQS,TARGETS,np,json,perf_counter)
from forecast_a import verified,PRIMARY,NOISE
from current_a import power_basis,physical_current
from contract import UPPER,load_states
from scipy.linalg import svd
import csv
from itertools import product

def save(file,rows):
    with (HERE/'evidence'/file).open('w',newline='') as stream:
        tab=csv.DictWriter(stream,fieldnames=list(rows[0]))
        tab.writeheader()
        tab.writerows(rows)

def split_current(Q,v):
    h=Q.conj().T@v
    return np.array([np.linalg.norm(z)**2 for z in (h[:4],h[4:],v-Q@h)],float)

def split_material(vh,r,n,e):
    alpha=vh@e
    return np.array([np.linalg.norm(z)**2 for z in (alpha[:r],alpha[r:n],e-vh[:n].T@alpha[:n])])

def original_current(fs,x):
    z=[]
    for f in fs:
        _,_,cache,d=f.evaluate(x)
        assert d<=1.e-5
        z.append(physical_current(f,x,cache))
    return np.array(z)

def score():
    _,files=verified(OUT)
    fs=fixtures(12)
    Q=[power_basis(f)[-1] for f in fs]
    with np.load(BASE/'legal/design.npz') as d:
        codes=d['codes']
    rows, spectra, raw=[] ,[],{}
    for target in TARGETS:
        start=perf_counter()
        with np.load(BASE/'vault'/f'{target}.npz') as d:
            x=d['x_projected'].ravel()
            tol=d['tolerance']
        with np.load(BASE/'legal'/f'{target}.npz') as d:
            sigma={s:d[f'coded_sigma_{s}'].item() for s in NOISE}
        blocks,js=[],[]
        maxgap=0.
        for i,f in enumerate(fs):
            s,ds,cache,rho=f.evaluate(x,jac=True)
            assert rho<1.e-5
            js.append(physical_current(f,x,cache))
            _,net=coded(s,load_states(codes,f.freq,tol),derivative=True)
            # Thin complex QR preserves the *real* metric after stacking.
            _,R=np.linalg.qr(net,mode='reduced')
            d=R@ds[UPPER]
            v=np.sin(np.arange(len(x)))
            full=net@(ds[UPPER]@v)
            maxgap=max(maxgap,abs(np.linalg.norm(full)/np.linalg.norm(d@v)-1))
            blocks.extend((d.real,d.imag))
        assert maxgap<1.e-9
        total_J=np.linalg.norm(js)**2
        ref_j=sum(split_current(q,j) for q,j in zip(Q,js))/total_J
        jac=np.vstack(blocks)
        assert jac.shape==(1088,1728)
        _,s,vh=svd(jac,full_matrices=False,check_finite=False)
        raw[target]=s
        n=np.count_nonzero(s>s[0]*1.e-10)
        for snr in NOISE:
            detectable=np.count_nonzero(s*.1*np.sqrt(x.size)>=sigma[snr])
            assert detectable<=n
            meta=dict(target=target,snr_db=snr,real_sigma=sigma[snr],detectable=detectable,
                      weak=n-detectable,numerical_null=x.size-n,qr_gap=maxgap,
                      J_A_truth=ref_j[0],J_B_truth=ref_j[1],J_blind_truth=ref_j[2])
            spectra.append(meta)
            for method in PRIMARY:
                p=files[target,snr,method]
                with np.load(p) as z:
                    xhat=z['x'].ravel()
                    sfit=z['s_fit']
                store=OUT/'currents'/f'{p.stem}.npy'
                js_hat=np.load(store).astype(complex) if store.exists() else original_current(fs,xhat).astype(np.complex64).astype(complex)
                assert js_hat.shape==(4,5184,16)
                jerr,delta,sgap=0.,np.zeros(3),0.
                for i,(q,j) in enumerate(zip(Q,js)):
                    a=js_hat[i]
                    e=a-j
                    dj=sfit[i]-fs[i].background_S
                    sgap=max(sgap,np.linalg.norm(power_basis(fs[i])[2]@a-dj)/max(np.linalg.norm(dj),1.e-12))
                    jerr+=np.linalg.norm(e)**2
                    delta+=split_current(q,e)
                assert sgap<1.e-5
                xe=xhat-x
                ex=split_material(vh,detectable,n,xe)
                cx=abs(ex.sum()/np.dot(xe,xe)-1)
                cj=abs(delta.sum()/jerr-1)
                assert max(cx,cj)<1.e-9
                row=dict(**meta,method=method,material_l2=np.linalg.norm(xe)/np.linalg.norm(x),
                         J_l2=np.sqrt(jerr/total_J),mat_closure=cx,J_closure=cj,J_wave_gap=sgap)
                for prefix,val,den,names in (('x',ex,x@x,('detectable','weak','numerical_null')),
                                             ('J',delta,total_J,('A','B','blind'))):
                    for name,z in zip(names,val):
                        row[f'{prefix}_{name}_square']=z
                        row[f'{prefix}_{name}_over_truth']=z/den
                        row[f'{prefix}_{name}_share']=z/val.sum()
                rows.append(row)
        print(target,'seconds',round(perf_counter()-start,3),'numerical real rank',n,flush=True)
    save('spectral_split.csv',rows)
    save('material_ranks.csv',spectra)
    np.savez_compressed(HERE/'evidence/material_spectra.npz',**raw)
    summary=[]
    for snr,method in product(NOISE,PRIMARY):
        group=[row for row in rows if row['snr_db']==snr and row['method']==method]
        summary.append(dict(snr_db=snr,method=method,**{k:np.median([row[k] for row in group])
                           for k in rows[0] if k not in ('target','snr_db','method')}))
    save('spectral_summary.csv',summary)

if __name__=='__main__':
    score()
