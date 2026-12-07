"""Predetermined near-aperture TE resonance comparison outside the inversion study."""
import json
from time import perf_counter

import numpy as np

from acquire import normalize_from_background, to_reference_plane
from geometry import LENGTHS, rotation, radial
from network import (Chart, calibrate, calibration_metrics, choose_compensations, exact_chart, hardware,
                     mixed_bridge, positive_series_root, scan_schedule, science_inputs, series_delta,
                     standards, sym, wave_noise)
from reference import RUN
from te_engine import Engine


def geometry(x,y):
    p=np.stack(np.broadcast_arrays(x,y),axis=-1)
    q=(p-[-.214,.037]) @ rotation(17)
    outer=radial(q,[.139,.125])<=1
    inner=radial(q-[.023,-.032],[.081,.063])<=1
    return outer*np.where(inner,6.9,5.2)


def compare():
    start=perf_counter()
    lx,ly=LENGTHS[2]
    f=float(np.hypot(2/(2*lx),1/(2*ly)))
    responses=[]
    for cells in (128,192):
        engine=Engine(cells,f,kind='reference')
        dz,_,diagnostic=engine.solve(geometry)
        responses.append((engine.z_b,dz,diagnostic))
    zb_phys,dz_phys,stats=responses[-1]
    n=6
    scale,tune=normalize_from_background(zb_phys[:n,:n])
    zb=to_reference_plane(zb_phys[:n,:n],scale,tune)
    z=to_reference_plane((zb_phys+dz_phys)[:n,:n],scale,tune)
    ideal,loads=standards(n)
    series=np.array([.55,1.65])[:,None,None]*np.diag(np.linspace(.80,1.22,n))
    ratio=1.65/.55
    mixed=mixed_bridge(n)
    b0,p0,bt,pt=hardware(n,f,2026120881,'unshared')
    nominal=Chart(-np.eye(n),np.sqrt(2)*np.eye(n),np.eye(n)+np.linalg.inv(zb))
    true_chart=exact_chart(z,bt,pt)
    background=exact_chart(zb,b0,p0)
    wf=sym(true_chart.apply(loads))
    _,_,std_long,_=scan_schedule(n,False)
    _,_,std_short,std_pilot=scan_schedule(n,True)
    rng=np.random.default_rng(2026120832)
    data=[]
    actual=[]
    for k in range(32):
        bg_noise=std_long[0]*wave_noise(rng,n,5)
        base,_=calibrate(ideal,loads,sym(background.apply(loads))+bg_noise,std_long[0],nominal)
        fixed,_=choose_compensations(zb,series,loads,base,std_long[0],std_long[5:])
        pilot,_=calibrate(ideal,loads,wf+std_pilot*wave_noise(rng,n,5),std_pilot,base)
        pw=sym(true_chart.apply(series_delta(z,series[1])+fixed[1]))+std_pilot*wave_noise(rng,n)[0]
        reason=None
        try:
            recon=positive_series_root(pilot.inverse(pw)-fixed[1],series[1])
            adaptive,_=choose_compensations(recon,series,loads,pilot,std_short[0],std_short[5:])
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as err:
            recon,adaptive,reason=zb,fixed.copy(),str(err)
        wa_noise,ws_noise=wave_noise(rng,n,5),wave_noise(rng,n,3)
        for name,comp,st in [('uncompensated',np.zeros_like(fixed),std_long),
                             ('fixed',fixed,std_long),('adaptive',adaptive,std_short)]:
            tf,rep=calibrate(ideal,loads,wf+st[0]*wa_noise,st[0],base)
            raw=sym(true_chart.apply(science_inputs(z,series,comp,mixed)))+st[5:,None,None]*ws_noise
            d0=tf.inverse(raw[0])-comp[0]
            d1=tf.inverse(raw[1])-comp[1]
            znew=sym((np.linalg.inv(d0)-ratio*np.linalg.inv(d1))/(ratio-1.))
            vals,vec=np.linalg.eigh(znew.real)
            passive=(vec*np.maximum(vals,1e-4))@vec.T+1j*znew.imag
            out={'repeat':k,'method':name,'root_fallback':reason,
                 'unclipped_z_rel_error':float(np.linalg.norm(znew-z)/np.linalg.norm(z)),
                 'passive_z_rel_error':float(np.linalg.norm(passive-z)/np.linalg.norm(z)),
                 'bare_z_clipped':bool(vals[0]<1e-4),'gls':rep,
                 **calibration_metrics(z,series,comp,mixed,true_chart,loads,st[0],st[5:])}
            data.append(out)
            actual.append((raw,comp))
    summary={'frequency_ratio':f,'electrical_deviation':float(np.linalg.norm(z-zb)/np.linalg.norm(zb)),
             'dz_mesh_change':float(np.linalg.norm(responses[0][1]-dz_phys)/np.linalg.norm(dz_phys)),
             'fvm_residual':float(stats['residual']),'seconds':perf_counter()-start,'details':data}
    for name in ('uncompensated','fixed','adaptive'):
        rows=[q for q in data if q['method']==name]
        summary[name]={'median_original_wave_rms_factor':float(np.median([q['series']['wave_rms_factor'] for q in rows])),
                       'median_original_wave_max_factor':float(np.median([q['series']['wave_max_factor'] for q in rows])),
                       'median_bare_error':float(np.median([q['passive_z_rel_error'] for q in rows])),
                       'root_fallbacks':sum(q['root_fallback'] is not None for q in rows)}
    (RUN/'resonant_results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(RUN/'resonant_waves.npz',z=z,zb=zb,loads=loads,z_fvm=zb_phys+dz_phys,
                        raw=np.stack([a for a,b in actual]),comp=np.stack([b for a,b in actual]))
    print(json.dumps({k:v for k,v in summary.items() if k!='details'},indent=2))


if __name__=='__main__':
    compare()
