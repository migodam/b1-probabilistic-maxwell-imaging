"""Independent re-selection from paid traces, continuous scatter and winding audit."""
import csv
import json
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from scipy.special import jv, yv, jvp, yvp, hankel1, h1vp
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = next(p for p in (Path.cwd(), *HERE.parents) if (p / "Gaussian").is_dir())
PRIOR = ROOT / ".artifacts/operator_fixedpoint_isp_20261202/basin"


def slab_scattering(points, sin_angles=(0., .4, .68)):
    """Characteristic matrix in an incoming/outgoing vacuum wave basis."""
    p = np.atleast_2d(points)
    k = 2*np.pi
    sin2 = np.asarray(sin_angles)[None,:]**2
    kz = k*np.sqrt(1-sin2)
    k1, k2 = (k*np.sqrt(1+q[:,None]-sin2) for q in p.T)
    c1, c2 = np.cos(.73*k1), np.cos(.48*k2)
    s1, s2 = np.sin(.73*k1), np.sin(.48*k2)
    a = c2*c1 - k1/k2*s2*s1
    b = c2*s1/k1 + c1*s2/k2
    c = -k2*s2*c1 - k1*c2*s1
    d = c2*c1 - k2/k1*s2*s1
    h22 = (a+d + 1j*(c/kz-kz*b))/2
    h21 = (a-d + 1j*(c/kz+kz*b))/2
    phase = np.exp(-1j*kz*1.21)
    t = phase / h22
    output = np.empty((len(p),len(sin_angles),2,2),complex)
    output[:,:,0,0], output[:,:,1,1] = -h21/h22, phase**2*np.conj(h21)/h22
    output[:,:,0,1], output[:,:,1,0] = t-1, t-1
    return output


def cylinder_scattering(points):
    """Continue the core flux across both interfaces by Wronskian minors."""
    p = np.atleast_2d(points)
    n = np.arange(15)[None,:]
    k = 2*np.pi
    kc, ks = (k*np.sqrt(1+q[:,None]) for q in p.T)
    a,b,r = .42,.70,1.42
    core, core_d = jv(n,kc*a), kc*jvp(n,kc*a)
    u = ks*yvp(n,ks*a)*core-yv(n,ks*a)*core_d
    v = jv(n,ks*a)*core_d-ks*jvp(n,ks*a)*core
    bdry = u*jv(n,ks*b)+v*yv(n,ks*b)
    normal = ks*(u*jvp(n,ks*b)+v*yvp(n,ks*b))
    coefficient = (bdry*k*jvp(n,k*b)-normal*jv(n,k*b)) / (
        normal*hankel1(n,k*b)-bdry*k*h1vp(n,k*b))
    return (coefficient*hankel1(n,k*r)*np.sqrt(np.where(n,2.,1.)))[:,:,None,None]


def winding(seed, truth, ns, angles=(0.,)):
    t = np.linspace(0,1,ns)
    path = truth + (seed[:,None,:]-truth)*t[None,:,None]
    transmission = (1+slab_scattering(path.reshape((-1,2)),angles)[:,:,1,0]).reshape(len(seed),ns,len(angles))
    changes = np.unwrap(np.angle(transmission),axis=1)
    total = changes[:,-1]-changes[:,0]
    increments = np.max(abs(np.diff(changes,axis=1)),axis=(0,1))
    if len(angles)==1:
        return total[:,0],float(increments[0])
    return total,increments


def verify(case, sec):
    directory = HERE / "basin" / case / (f"{int(sec*1000)}ms")
    tracepath = directory / "audits.npz"
    costs = json.loads((directory / "costs.json").read_text())
    with (directory / "metrics.csv").open() as stream:
        report = {(r["method"],int(r["i"]),int(r["j"])):r for r in csv.DictReader(stream)}
    with np.load(PRIOR / case / "observation.npz") as f:
        truth, vol, raw = f["truth"], f["volume"], f["data"]
    forward = slab_scattering if case=="slab" else cylinder_scattering
    keys, points, scores = [], [], []
    late = 0
    with np.load(tracepath) as pack:
        for row in costs["rows"]:
            key = row["method"], row["i"], row["j"]
            a = pack[row["key"]]
            on = a[a[:,0] <= sec]
            point = on[np.argmin(on[:,2])]
            rec = report[key]
            np.testing.assert_array_equal(point[2:5], [float(rec["paid_original_fit"]),
                float(rec["selected_x"]), float(rec["selected_y"])])
            late += len(a)-len(on)
            keys.append(key)
            points.append(point[3:5])
            scores.append(point[2])
    points, scores = np.asarray(points), np.asarray(scores)
    norms = np.sqrt(((points-truth)**2*vol).sum(axis=1)/((truth**2*vol).sum()))
    unique,index = np.unique(points, axis=0, return_inverse=True)
    values = forward(unique)[index]
    physical = np.linalg.norm((values-raw).reshape(len(values),-1),axis=1) / np.linalg.norm(raw)
    wins = (scores <= 1e-7) & (physical <= 1e-7) & (norms <= 1e-5)
    flags = {key:bool(w) for key,w in zip(keys,wins)}
    for key,status in flags.items():
        assert status == (report[key]["success"] == "True")
    order = [(i,j) for i in range(13) for j in range(13)]
    result = {arm:np.array([flags[arm,*q] for q in order]) for arm in ("dbim","rytov","phase_flow")}
    gains = result["phase_flow"] & ~result["dbim"]
    losses = result["dbim"] & ~result["phase_flow"]
    n_gain,n_loss = int(sum(gains)), int(sum(losses))
    comparisons = {"strict":{arm:int(sum(v)) for arm,v in result.items()},
        "phase_gains":n_gain,"phase_losses":n_loss, "p_grid_descriptive_two_sided":
            float(binomtest(n_gain, n_gain+n_loss).pvalue), "late_records":late,
        "count":len(flags), "max_abs_independent_continuum_residual_difference":float(max(
            abs(v-float(report[k]["continuum_original_fit"])) for k,v in zip(keys,physical))),
        "truth_complex_port_check":float(np.linalg.norm(raw-forward(truth)[0])/np.linalg.norm(raw))}
    if case=="slab":
        seed = np.array([[float(report["dbim",*q][c]) for c in ("seed_x","seed_y")] for q in order])
        angles = (0.,.4,.68)
        coarse_by_angle,_ = winding(seed,truth,129,angles)
        by_angle,increments = winding(seed,truth,257,angles)
        winding_angle,coarse = by_angle[:,0],coarse_by_angle[:,0]
        above = abs(winding_angle)>np.pi
        comparisons["normal_transmission_offline_winding"] = {
            "definition":"unwrapped phase of full complex normal transmission along the truth-to-seed straight material segment",
            "samples":257, "doubling_difference_max_rad":float(max(abs(winding_angle-coarse))),
            "largest_step_rad":float(increments[0]),"over_half_turn":int(sum(above)),
            "under_or_equal_half_turn":int(sum(~above)),
            "near_cutoff_abs_margin_rad":float(min(abs(abs(winding_angle)-np.pi))),
            "gains_over_half_turn":int(sum(gains&above)), "losses_over_half_turn":int(sum(losses&above)),
            "phase_success_over_half_turn":int(sum(result["phase_flow"]&above)),
            "dbim_success_over_half_turn":int(sum(result["dbim"]&above)),
            "gains_under_or_equal_half_turn":int(sum(gains&~above)), "losses_under_or_equal_half_turn":int(sum(losses&~above))}
        full = abs(by_angle)>np.pi
        comparisons["all_three_transmissions"] = {"tangential_sines":list(angles),
            "all_angles_doubling_difference_max_rad":float(abs(by_angle-coarse_by_angle).max()),
            "all_angles_largest_step_rad":float(increments.max()),"groups":{}}
        for name,mask in (("sine_0",full[:,0]),("sine_.40",full[:,1]),("sine_.68",full[:,2]),
                          ("any_angle",full.any(axis=1)),("all_angles",full.all(axis=1))):
            comparisons["all_three_transmissions"]["groups"][name] = {
                "n":int(sum(mask)),"dbim_strict":int(sum(result["dbim"]&mask)),
                "phase_flow_strict":int(sum(result["phase_flow"]&mask)),
                "paired_gain":int(sum(gains&mask)),"paired_loss":int(sum(losses&mask))}
    return comparisons


def main():
    wall, cpu = perf_counter(), process_time()
    results = {case:{str(cap):verify(case,cap) for cap in (.2,.9)} for case in ("slab","cylinder")}
    make_winding_plot(results["slab"]["0.2"])
    results["cost_seconds"] = {"wall":perf_counter()-wall,"cpu":process_time()-cpu}
    (HERE/"astra_check_gate0.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(json.dumps(results["slab"]["0.2"],indent=2))


def make_winding_plot(scored):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = HERE / "basin/slab/200ms"
    with (directory / "metrics.csv").open() as f:
        records = {(r["method"],int(r["i"]),int(r["j"])):r for r in csv.DictReader(f)}
    order = [(i,j) for i in range(13) for j in range(13)]
    seeds = np.array([[float(records["dbim",*key][z]) for z in ("seed_x","seed_y")] for key in order])
    truth = np.array([3.2,6.1])
    turn,_ = winding(seeds,truth,257)
    coarse = abs(turn) > np.pi
    win = {name:np.array([records[name,*k]["success"]=="True" for k in order])
           for name in ("dbim","phase_flow")}
    figure,(ax,bars) = plt.subplots(1,2,figsize=(9.2,4.55),gridspec_kw={"width_ratios":[1.1,1]},
                                    layout="constrained")
    for group,color,label in ((coarse,"#c1c6c9",r"$|\Delta\phi|>\pi$"),
                              (~coarse,"#f6ebd7",r"$|\Delta\phi|\leq\pi$")):
        ax.scatter(seeds[group,0],seeds[group,1],marker="s",s=89,color=color,label=label,edgecolors="none")
    gained, lost = win["phase_flow"] & ~win["dbim"], win["dbim"] & ~win["phase_flow"]
    for group,marker,color,label in ((gained,"^","#11637a","Flow gain"),
                                     (lost,"x","#be4e2d","Flow loss"),
                                     (win["dbim"] & win["phase_flow"],"o","#282e36","Both solve")):
        ax.scatter(seeds[group,0],seeds[group,1],s=32,marker=marker,color=color,label=label)
    ax.set(xlabel=r"Starting layer 1 contrast $\chi_1$",ylabel=r"Starting layer 2 contrast $\chi_2$",
           title="Paired outcomes from all 169 starts",aspect="equal",xlim=(-.6,10.6),ylim=(-.6,10.6))
    ax.set_xticks([0,2,4,6,8,10])
    ax.set_yticks([0,2,4,6,8,10])
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=3,frameon=False,fontsize=8)
    stats = scored["normal_transmission_offline_winding"]
    groups = (coarse,~coarse)
    y = np.arange(2)
    for offset,name,label,color in ((-.16,"dbim","DBIM","#515b6d"),(.16,"phase_flow","Phase-Flow","#11637a")):
        counts = np.array([sum(win[name]&g) for g in groups])
        totals = np.array([g.sum() for g in groups])
        widths = counts/totals*100
        bars.barh(y+offset,widths,height=.27,label=label,color=color)
        for y0,width,n,d in zip(y+offset,widths,counts,totals):
            bars.text(width+.8,y0,f"{n}/{d}",va="center",fontsize=9)
    bars.set_yticks(y,[r"$|\Delta\phi|>\pi$",r"$|\Delta\phi|\leq\pi$"])
    bars.invert_yaxis()
    bars.set_xlim(0,49)
    bars.set_xlabel("Strictly recovered starts (%)")
    bars.set_title("Success by normal-incidence phase")
    bars.spines[["right","top"]].set_visible(False)
    bars.legend(loc="upper right",frameon=False)
    figure.suptitle("Two-layer slab at the 200 ms gate",fontsize=14,weight="bold")
    assert stats["gains_over_half_turn"] == int(sum(gained&coarse))
    figure.savefig(HERE/"astra_check_slab_winding.png",dpi=165,bbox_inches="tight")
    plt.close(figure)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
