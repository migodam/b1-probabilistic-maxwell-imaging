"""Offline dispersion versus grid differences, using the true mounted fixture."""
import os
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[variable]="1"

import argparse
import csv
import json
from time import perf_counter, process_time
from pathlib import Path
import numpy as np
from b_model import CASES, FREQ, RUN, HERE, BASE, contract, ensure_design
from b_acquire import (setup_tolerance, KINDS, nominal_data, load_blocks, thermal,
                       down, read_sweep, SEED)
from b_factor import NARROW, FACTORS

OUT = HERE/"evidence"
SIGMA_REAL = contract.acquisition_times(70)["coded"]["thermal_sigma"]
BLOCKS = ("coded","h1","h2","h12")


def save_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def relative(x, ref):
    return float(np.linalg.norm(x-ref)/np.linalg.norm(ref))


def direct(states, gamma):
    """Load the complete 16x16 independent network and compare with the Schur solve."""
    a = contract.ACTIVE
    p = np.setdiff1d(np.arange(16),a)
    w,h = [],[]
    for s,g in zip(states,gamma,strict=True):
        loop = np.zeros((len(g),16),complex)
        loop[:,p] = g
        lhs = np.eye(16) - loop[:,:,None]*s[:16,:16]
        excitation = np.linalg.solve(lhs, np.eye(16)[:,a])
        w.append(s[a,:16] @ excitation)
        h.append(s[16:,:16] @ excitation)
    return dict(coded=np.stack(w[:-1]),h1=np.stack(h[:-1]),h2=w[-1],h12=h[-1])


def flatten(d, frequencies):
    result = {k:contract.take_upper(d[k]) if k in ("coded","h2") else d[k].ravel() for k in BLOCKS}
    for i,f in enumerate(frequencies[:-1]):
        result[f"coded_{f:.1f}"]=contract.take_upper(d["coded"][i])
        result[f"h1_{f:.1f}"]=d["h1"][i].ravel()
    return result


def summarize(case, n, band, states, frequencies, gamma):
    blocks = {}
    error = []
    for kind in (*KINDS,"blank"):
        s = states[kind+"_s"]
        receiver = load_blocks(s,gamma)
        independent = direct(s,gamma)
        error.extend([relative(independent[k],receiver[k]) for k in BLOCKS])
        blocks[kind] = flatten(receiver,frequencies)
    if max(error) > 1e-11:
        raise ValueError("Full-network loading disagrees with the Schur approach")
    rows = []
    ref,blank = blocks["fine"],blocks["blank"]
    for key,label in (("constant","constant"),("coarse","grid"),("galerkin","galerkin")):
        row = dict(case=case,n_fine=n,n_coarse=n//2,band=band,substitution=label)
        for name in ref:
            delta = np.linalg.norm(blocks[key][name]-ref[name])
            row[name+"_sigma"] = float(delta/(np.sqrt(2*ref[name].size)*SIGMA_REAL))
            row[name+"_relative"] = float(delta/np.linalg.norm(ref[name]-blank[name]))
        rows.append(row)
    comparison = []
    for label in ("grid","galerkin"):
        grid = next(row for row in rows if row["substitution"]==label)
        for name in ref:
            const = rows[0][name+"_sigma"]
            diff = grid[name+"_sigma"]
            comparison.append(dict(case=case,n_fine=n,n_coarse=n//2,band=band,grid=label,group=name,
                                   constant_sigma=const,grid_sigma=diff,ratio=const/diff,
                                   gt_1=int(const>diff),gt_2=int(const>2*diff)))
    return rows,comparison,max(error)


def verify_measurements(case, vault, codes):
    with np.load(RUN/"legal"/f"{case}.npz") as legal:
        assert set(legal.files)=={"coded_70","coded_sigma_70"}
        rng,tol=setup_tolerance(case)
        np.testing.assert_array_equal(vault["tolerance"],tol)
        np.testing.assert_array_equal(vault["real_gamma"],nominal_data(case,codes,FREQ))
        for key in ("theta","eps"):
            np.testing.assert_allclose(down(vault[key+"32"]),vault[key+"16"],atol=1e-14)
        clean=load_blocks(vault["fine_s"],vault["real_gamma"])
        blank=load_blocks(vault["blank_s"],vault["real_gamma"])
        for key in BLOCKS:
            observation = legal if key=="coded" else vault
            assert SIGMA_REAL==float(observation[key+"_sigma_70"])
            noise=thermal(rng,clean[key].shape,symmetric=key in ("coded","h2"))
            np.testing.assert_allclose(clean[key],vault[key+"_clean"],atol=1e-13,rtol=0)
            np.testing.assert_allclose(blank[key],vault[key+"_blank"],atol=1e-13,rtol=0)
            np.testing.assert_allclose(clean[key]+SIGMA_REAL*noise,observation[key+"_70"],atol=1e-13,rtol=0)
    return dict(case=case,seed=SEED+CASES.index(case),target=int(vault["mask32"].sum()),
                roi=int(vault["roi32"].sum()),roi_mass=float(vault["roi_fraction32"].sum()),
                roi_coarse=int(vault["roi16"].sum()))


def audit_summary(audits):
    rows=[]
    for a in audits:
        row={k:v for k,v in a.items() if k not in ("ledger","per_rhs_original_residuals")}
        row.update({k:v for k,v in a["ledger"].items() if not k.endswith("_bytes_sampled")})
        rows.append(row)
    stats = dict(calls=len(rows),max_residual=max(r["max_original_residual"] for r in rows))
    for k in ("wall_s","cpu_s","forward_solve_rhs","mps_solve_calls","mps_cpu_c128_audit_rhs",
              "mps_cpu_c128_audit_wall_s","mps_resident_wall_s","mps_cpu_fallback_calls",
              "gmres_rhs","original_audit_rhs","green_apply_rhs"):
        stats[k]=sum(r.get(k,0) for r in rows)
    checks = [r for r in rows if r["device"]!="reused"]
    for k in ("main_spectral_norm_s","max_coded_norm","max_gamma","impedance_reciprocity",
              "mps_peak_live_bytes","mps_driver_bytes"):
        stats["max_"+k.removeprefix("max_")]=max(r.get(k,0) for r in checks)
    stats["min_z16"]=min(r["main_min_hermitian_z"] for r in checks)
    assert stats["max_residual"]<=3e-6 and stats["max_main_spectral_norm_s"]<=1+1e-6
    return rows,stats


def run(factor=False):
    t,c=perf_counter(),process_time()
    codes=ensure_design()
    rows, ratios, replay, audits, samples, costs = [], [], [], [], [], []
    settings = [(32,"wide",FREQ)]
    if factor:
        settings += [(32,"narrow",NARROW),(24,"wide",FREQ),(24,"narrow",NARROW)]
    for n,band,frequencies in settings:
        main = (n==32 and band=="wide")
        folder = FACTORS/f"{n}_{band}"
        for case in (CASES[:4] if factor else CASES):
            if main:
                with np.load(RUN/"vault"/f"{case}.npz") as archive:
                    states={k:archive[k] for k in archive.files if k.endswith("_s")}
                    if not factor:
                        samples.append(verify_measurements(case,archive,codes))
                        reports=json.loads((RUN/"vault"/f"{case}_audit.json").read_text())["solver"]
                        audits.extend(reports)
            else:
                states,reports=read_sweep(case,KINDS,frequencies,folder)
                audits.extend([dict(**r,band=band) for r in reports])
            gamma=nominal_data(case,codes,frequencies)
            result,ratio,err=summarize(case,n,band,states,frequencies,gamma)
            rows+=result
            ratios+=ratio
            replay.append(err)
        if not main:
            for key in ("runs","setup"):
                costs.extend([dict(record=key,**json.loads(line)) for line in
                              (folder/f"{key}.jsonl").read_text().splitlines()])
    lineage,stats=audit_summary(audits)
    counts=[]
    for n,band,_ in settings:
        for grid in ("grid","galerkin"):
            for key in BLOCKS:
                subset = [row for row in ratios if row["n_fine"]==n and row["band"]==band and
                          row["grid"]==grid and row["group"]==key]
                counts.append(dict(n=n,band=band,grid=grid,group=key,cases=len(subset),
                                   median_ratio=float(np.median([r["ratio"] for r in subset])),
                                   gt_1=sum(r["gt_1"] for r in subset),gt_2=sum(r["gt_2"] for r in subset)))
    tag="b_check_factor" if factor else "b_check"
    save_table(OUT/f"{tag}_dispersion.csv",rows)
    save_table(OUT/f"{tag}_ratios.csv",ratios)
    save_table(OUT/f"{tag}_physics.csv",lineage)
    save_table(OUT/f"{tag}_counts.csv",counts)
    summary=dict(max_loading_relative=max(replay),audit=stats,control_wall_s=perf_counter()-t,
                 control_cpu_s=process_time()-c,samples=samples,extra_costs=costs)
    contract.write_json(OUT/f"{tag}_control.json",summary)
    print(json.dumps(stats,indent=2))
    for row in counts:
        print(row)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor",action="store_true")
    run(parser.parse_args().factor)
