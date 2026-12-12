"""Post hoc only: an exact wave identity for the state error in saved PF candidates."""
import sys, json,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'cavity'))
from common import (np,GEOS,CACHE,study_for,COND,effective_waves,endpoint,load_transfer,load,
                    read_npz,solve_current,sym,upper,vscale,normsq)

def compare():
    assert len(json.loads((CACHE/'seal.json').read_text())['rows'])==84
    rows=[]
    for geo in GEOS:
        st=study_for(geo)
        a=st.arrays
        active,gamma=a['p4_active'],a[COND+'_gamma']
        s0,b,c,g,q=effective_waves(st.model,active)
        for i,obj in enumerate(a['objects']):
            for method in ['pf-a','pf']:
                z=read_npz(endpoint(geo,i,method))
                p=read_npz(endpoint(geo,i,method,'scored'))
                # The auxiliary file is for the final step. Do not match it to an earlier material.
                assert z['selected_step']==len(z['x_trace'])-1
                assert np.array_equal(p['x'],z['x_trace'][-1])
                ja,ju=p['J'],z['currents_last']
                meta=json.loads(z['receipt'].item())
                sig=meta['combined_component_sigma']
                error=ju-ja
                x=vscale(p['x'])
                h=ju-x*(b+g@ju)
                recovered=solve_current(b,g,p['x'])
                lhs=error-x*(g@error)
                y=a[COND+'_raw'][i]
                sp=s0+sym(c@ja)
                su=s0+sym(c@ju)
                w1=load_transfer(sp,active,gamma)
                w2=load_transfer(su,active,gamma)
                rp=upper(load(sp,active,gamma)[0]-y).ravel()
                ru=upper(load(su,active,gamma)[0]-y).ravel()
                def push(d):
                    return upper(w1.transpose(0,2,1)@sym(c@d)@w2).ravel()
                def rms(w):
                    return np.linalg.norm(w)/(np.sqrt(2*len(w))*sig)
                def proj(v):
                    return v-q@(q.conj().T@v)
                adj=push(error)
                blind=proj(error)
                u0=proj(ju-p['J_ref'])
                e0=proj(ja-p['J_ref'])
                row=dict(geometry=geo,object=str(obj),method=method,
                    relative_h=np.linalg.norm(h)/np.linalg.norm(ju),
                    gap_over_state=np.linalg.norm(error)/np.linalg.norm(h),
                    aux_phys_gap_over_physical=np.linalg.norm(error)/np.linalg.norm(ja),
                    gap_in_kernel=normsq(blind)/normsq(error),
                    relative_skew=np.linalg.norm(c@ju-sym(c@ju))/np.linalg.norm(c@ju),
                    aux_dark_sq_over_true=normsq(u0)/normsq(p['J_ref']),
                    physics_dark_sq_over_true=normsq(e0)/normsq(p['J_ref']),
                    aux_sigma=rms(ru),physical_sigma=rms(rp),correction_sigma=rms(adj),
                    wave_identity=np.linalg.norm(ru-rp-adj)/np.linalg.norm(rp),
                    state_identity=np.linalg.norm(h-lhs)/np.linalg.norm(h),
                    rematch=np.linalg.norm(recovered-ja)/np.linalg.norm(ja),
                    adjusted_blind_term=np.linalg.norm(push(blind))/np.linalg.norm(rp))
                assert max(row[k] for k in ('wave_identity','state_identity','rematch','adjusted_blind_term'))<1e-9
                rows.append(row)
        for method in ['pf-a','pf']:
            chunk=[r for r in rows if r['geometry']==geo and r['method']==method]
            print(geo,method,{k:round(float(np.median([r[k] for r in chunk])),5) for k in rows[0] if k not in ('geometry','object','method')},flush=True)
    with (HERE/'evidence/defect.csv').open('w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
if __name__=='__main__':
    compare()
