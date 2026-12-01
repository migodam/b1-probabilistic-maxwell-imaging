"""First-order thermal covariance from anonymous fits and public loading calibration."""
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from gate1 import OUT as GATE1, record
from loaded_vie import interface, offdiag, R
from measurement import CHAINS


def impedance_coordinates(s):
    """Columns are d[offdiag Z] for symmetric scattering coordinates."""
    n = len(s)
    p,q = np.triu_indices(n)
    inv = np.linalg.solve(np.eye(n)-s,np.eye(n))
    z = 2*R*(inv[:,p][:,None,:] * inv[q,:].T[None,:,:]
        + (p!=q)[None,None,:] * inv[:,q][:,None,:] * inv[p,:].T[None,:,:])
    z[np.diag_indices(n)] = 0
    return z.reshape(n*n,len(p)), p==q


def thermal_rms_ohm(s, sigma_per_component, launched_amp, gammas=None,
                    active=None, chains=CHAINS):
    """Convert component-level wave noise to RMS Frobenius impedance noise."""
    sig = sigma_per_component/launched_amp
    zjac, diagonal = impedance_coordinates(s)
    if gammas is None:
        return dict(rms_ohm=float(sig*np.linalg.norm(zjac*np.sqrt(1+diagonal))),
                    min_jacobian_sv=None,max_jacobian_sv=None)
    p,q = np.triu_indices(len(s))
    r,c = np.triu_indices(len(chains))
    drive = np.eye(len(s))[:,chains]
    a = np.linalg.solve(np.eye(len(s))-gammas@s,np.broadcast_to(drive,(len(gammas),*drive.shape)))
    j = a[:,p[:,None],r]*a[:,q[:,None],c]
    j += (p!=q)[None,:,None]*a[:,q[:,None],r]*a[:,p[:,None],c]
    j = j.transpose(0,2,1)[active[:,c]]
    _, sv, vh = np.linalg.svd(j,full_matrices=False)
    x = (zjac@vh.conj().T)/sv
    return dict(rms_ohm=float(np.sqrt(2)*sig*np.linalg.norm(x)),
                min_jacobian_sv=float(sv[-1]),max_jacobian_sv=float(sv[0]))


def gate1():
    levels = {"calibrated_quiet":2e-7,"calibrated_stress":2e-6}
    out = {}
    with (np.load(GATE1/"public_protocol.npz") as public, np.load(GATE1/"fits.npz") as estimates):
        g,active = public["calibrated"][public["train"]],public["active_train"]
        for key in [k for k in estimates.files if k.endswith("_direct") or k.endswith("_virtual")]:
            n = next((v for v in levels if v in key),None)
            if n is None:
                continue
            method=key.rsplit("_",1)[1]
            args=() if method=="direct" else (g,active)
            out[key]=thermal_rms_ohm(estimates[key],levels[n],public["amp_"+method],*args)
    with (np.load(GATE1/"public_protocol.npz") as public, np.load(GATE1/"fits.npz") as estimates,
          np.load(GATE1/"scoring_truth.npz") as truth):
        for key,v in out.items():
            tag=key[:8]
            task=np.linalg.norm(offdiag(interface(truth[tag+"_s"])-public["z_empty"]))
            rms=np.linalg.norm(offdiag(interface(estimates[key])-interface(truth[tag+"_s"])))
            v["actual_error_ohm"] = float(rms)
            v["offline_rms_over_true_target"] = float(v["rms_ohm"]/task)
            v["offline_actual_over_rms"] = float(rms/v["rms_ohm"])
    record(GATE1/"thermal_covariance.json",
           dict(contract="first-order real/imaginary independent IF noise, estimator point from observed reads; no launch, load or amplitude/phase calibration systematic covariance",
                rows=out))


def transfer():
    out_gate2=GATE1.parent/"gate2_virtual"
    amplitudes={"quiet":2e-7,"grade2_calibrated":1.2e-6}
    out={}
    with (np.load(out_gate2/"public_protocol.npz") as public, np.load(out_gate2/"fits.npz") as estimates):
        for key in estimates.files:
            tag,freq,mode=key.split("_",2)
            mode,arm=mode.rsplit("_",1)
            if mode not in amplitudes:
                continue
            args=() if arm=="direct" else (public[f"{freq}_virtual_g"],public[f"{freq}_virtual_mask"],(0,1,2))
            out[key]=thermal_rms_ohm(estimates[key],amplitudes[mode],public[f"{freq}_{arm}_amp"],*args)
    with np.load(out_gate2/"scoring_arrays.npz") as truth:
        for key,v in out.items():
            tag,band,*_=key.split("_")
            v["offline_thermal_rms_over_true_target"] = float(v["rms_ohm"]/np.linalg.norm(truth[f"{tag}_{band}_signal"]))
    record(out_gate2/"thermal_covariance.json",dict(
        contract="linearized IF noise alone; total grade-2 arm also has independent receiver, launch and load perturbations",
        rows=out))


if __name__=="__main__":
    with threadpool_limits(1):
        gate1()
        transfer()
