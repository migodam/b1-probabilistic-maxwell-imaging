"""Preselected two-frequency transfer check with anchored 3-chain acquisition."""
import hashlib
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
from diagnostic import design
from gate1 import record, wave_error
from loaded_vie import LoadedVIE, interface, offdiag, shell_cells
from measurement import LoadAction, acquire_runs, active_sources, load_protocol, predict, virtual_recover

OUT = STUDY / "results" / "gate2_virtual"
CHAINS = (0, 1, 2)
ENERGY = design.PORTS * design.POWER_W * design.DWELL_S
PRESELECT = (0,12), ("hidden_0","hidden_1","shell_d110_chi2")


def jitter(actions, rng):
    act = []
    for a in actions:
        ports = np.flatnonzero(np.any(a.gamma != 0, axis=0))
        rng_part = rng.normal(size=(len(ports),len(ports))) + 1j*rng.normal(size=(len(ports),len(ports)))
        g = a.gamma.copy()
        g[np.ix_(ports,ports)] += design.LOAD_STD * .5 * (rng_part+rng_part.T)
        act.append(LoadAction(a.name, a.mode, g, a.disabled_sources))
    return act


def acquisition():
    start,cpu=perf_counter(),process_time()
    OUT.mkdir(exist_ok=True)
    a,_=load_protocol(chains=CHAINS,anchor=True)
    tr=[v for v in a if not v.mode.endswith("held")]
    direct=[LoadAction("direct","direct",np.zeros((8,8),complex))]
    mt=active_sources(tr,CHAINS)
    raws, offline, proto, ledger = {},{},{},{}
    for i in PRESELECT[0]:
        spec=design.specimen(i)
        for gr in [v for v in design.GRADES if v.name in PRESELECT[1]]:
            tag=hashlib.sha256(f"g2-virtual:ds018:{i}:{gr.name}".encode()).hexdigest()[:13]
            for band in design.BANDS:
                key=f"{tag}_{band}"
                ref=LoadedVIE(32,band)
                w=LoadedVIE(32,band,hidden_positions=spec.positions[:gr.count]) if gr.count else ref
                target=design.target_cells(w.disk,spec)
                shell=shell_cells(w.disk,gr.thickness,gr.contrast,profile_seed=spec.shell_seed)
                state=w.setup(target+shell,design.local_series(spec,band,gr.count))
                nat=design.hidden_load(spec,band,gr.count)
                he=[LoadAction("grade2_held","held",design.holdout_gamma(band))]
                z0=ref.z0
                signal=offdiag(ref.setup(target).z-z0)
                offline[f"{key}_target"]=target
                offline[f"{key}_chi"]=target+shell
                offline[f"{key}_signal"]=signal
                offline[f"{key}_grade"]=gr.name
                offline[f"{key}_specimen"]=i
                rng=np.random.default_rng(7037762+9001*i+band)
                def read_gain():
                    return np.exp(rng.normal(0,design.GAIN_STD,8)+1j*rng.normal(0,design.PHASE_STD_RAD,8))
                tx,rx=read_gain(),read_gain()
                jtr,jhe=jitter(tr,rng),jitter(he,rng)
                for arm, actions, fault, chains, energy in (
                        ("direct",direct,direct,tuple(range(8)),ENERGY),
                        ("virtual",tr,jtr,CHAINS,ENERGY),("held",he,jhe,CHAINS,3*design.POWER_W*design.DWELL_S)):
                    mask=active_sources(actions,chains)
                    exact,log,amp=acquire_runs(w,state,actions,chains,energy,nat,
                        independent_indices=(0,len(actions)-1),dwell_s=design.DWELL_S)
                    distorted,logged,_=acquire_runs(w,state,fault,chains,energy,nat,tx=tx[list(chains)],
                        independent_indices=(0,len(actions)-1),dwell_s=design.DWELL_S)
                    noise=(rng.normal(size=exact.shape)+1j*rng.normal(size=exact.shape))*mask[:,None,:]
                    ck=f"{key}_{arm}"
                    raws[ck+"_ideal"]=exact
                    raws[ck+"_quiet"]=exact+2e-7*noise
                    raws[ck+"_grade2_calibrated"]=distorted*rx[None,list(chains),None]+design.IF_NOISE_SQRT_W*noise
                    proto[f"{band}_{arm}_amp"]=amp
                    proto[f"{band}_{arm}_g"]=np.array([a.gamma for a in actions])
                    proto[f"{band}_{arm}_mask"]=mask
                    ledger[ck]=dict(exact=log,grade2=logged)
                proto[f"{band}_empty_s"]=ref.matched(ref.setup(np.zeros(ref.disk.n)))
                proto[f"{band}_empty_z"]=z0
    np.savez_compressed(OUT/"waves.npz",**raws)
    np.savez_compressed(OUT/"scoring_arrays.npz",**offline)
    np.savez_compressed(OUT/"public_protocol.npz",**proto)
    record(OUT/"acquisition.json",dict(wall_s=perf_counter()-start,cpu_s=process_time()-cpu,
             dwell_s=design.DWELL_S, matched_direct_or_virtual_total_energy_J=ENERGY, ledger=ledger,
             grade2_receiver_sigma_sqrtW=design.IF_NOISE_SQRT_W,
             grade2_amplitude_sigma=design.GAIN_STD,grade2_phase_sigma_rad=design.PHASE_STD_RAD,
             grade2_gamma_sigma_real_or_imag=design.LOAD_STD))


def solve():
    online={}
    nind=36
    with (np.load(OUT/"waves.npz") as ys,np.load(OUT/"public_protocol.npz") as p):
        for dkey in (k for k in ys.files if "_direct_" in k):
            lab,mode=dkey.split("_direct_")
            band=lab.split("_")[1]
            gamma=p[f"{band}_virtual_g"]
            active=p[f"{band}_virtual_mask"]
            s0=p[f"{band}_empty_s"]
            d=ys[dkey][0]/p[f"{band}_direct_amp"]
            d=.5*(d+d.T)
            obs=ys[f"{lab}_virtual_{mode}"]/p[f"{band}_virtual_amp"]
            init,_=virtual_recover(obs[:nind],gamma[:nind],s0,CHAINS)
            virt,_=virtual_recover(obs,gamma,s0,CHAINS,warm=init,active=active)
            online[f"{lab}_{mode}_direct"],online[f"{lab}_{mode}_virtual"]=d,virt
    np.savez_compressed(OUT/"fits.npz",**online)


def assess():
    rows=[]
    with (np.load(OUT/"waves.npz") as ys,np.load(OUT/"public_protocol.npz") as p,
          np.load(OUT/"scoring_arrays.npz") as a,np.load(OUT/"fits.npz") as f):
        for key in [k.removesuffix("_signal") for k in a.files if k.endswith("_signal")]:
            band=int(key.split("_")[1])
            s=ys[f"{key}_direct_ideal"][0]/p[f"{band}_direct_amp"]
            true_z=interface(s)
            signal=a[f"{key}_signal"]
            target_norm=np.linalg.norm(signal)
            contamination=offdiag(true_z-p[f"{band}_empty_z"])-signal
            truth_held=ys[f"{key}_held_ideal"][0]
            rho=np.linalg.norm(contamination)/target_norm
            fixture_rows=[]
            for mode in ("ideal","quiet","grade2_calibrated"):
                for arm in ("direct","virtual"):
                    sfit=f[f"{key}_{mode}_{arm}"]
                    pred=predict(sfit,p[f"{band}_held_g"][0],CHAINS)*p[f"{band}_held_amp"]
                    score=wave_error(pred,truth_held)
                    zw=interface(sfit)
                    fixture_rows.append(dict(mode=mode,arm=arm,
                        target_normalized_reconstruction=float(np.linalg.norm(offdiag(zw-true_z))/target_norm),
                        held_clean=score, held_observed=wave_error(pred,ys[f"{key}_held_{mode}"][0]),
                        S_max_singular=float(np.linalg.norm(sfit,2)),S_relative=float(np.linalg.norm(sfit-s)/np.linalg.norm(s)),
                        measured_nonlocal_known_target_ratio=float(np.linalg.norm(offdiag(zw-p[f"{band}_empty_z"])-signal)/target_norm)))
            rows.append(dict(id=key,specimen=int(a[f"{key}_specimen"]),grade=str(a[f"{key}_grade"]),
                             frequency_MHz=band,physical_rho=float(rho),target_norm_ohm=float(target_norm),fits=fixture_rows))
    record(OUT/"scores.json",dict(rows=rows))


if __name__=="__main__":
    with threadpool_limits(1):
        acquisition()
        solve()
        assess()
