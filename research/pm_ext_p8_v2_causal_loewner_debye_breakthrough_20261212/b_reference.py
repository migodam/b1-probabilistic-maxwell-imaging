"""Offline reference-grid sensitivity from existing S matrices, no new field solves."""
import csv
from time import perf_counter, process_time
from b_control import (CASES, FACTORS, FREQ, KINDS, NARROW, OUT, RUN, SIGMA_REAL,
                       contract, ensure_design, flatten, load_blocks, nominal_data, np, read_sweep,
                       save_table)


def loaded(case,n,band,frequencies,gamma):
    if n==32 and band=="wide":
        with np.load(RUN/"vault"/f"{case}.npz") as source:
            states={k:source[k] for k in source.files if k.endswith("_s")}
    else:
        states,_=read_sweep(case,KINDS,frequencies,FACTORS/f"{n}_{band}")
    return {k:flatten(load_blocks(states[k+"_s"],gamma),frequencies)
            for k in (*KINDS,"blank")}


def main():
    start,cpu=perf_counter(),process_time()
    codes=ensure_design()
    rows=[]
    for band,frequencies in (("narrow",NARROW),("wide",FREQ)):
        for case in CASES[:4]:
            g=nominal_data(case,codes,frequencies)
            low=loaded(case,24,band,frequencies,g)
            high=loaded(case,32,band,frequencies,g)
            for group,ref in high["fine"].items():
                np.testing.assert_array_equal(low["blank"][group],high["blank"][group])
                unit=np.sqrt(2*ref.size)*SIGMA_REAL
                grid24=low["fine"][group]-ref
                grid16=high["galerkin"][group]-ref
                coll16=high["coarse"][group]-ref
                const=high["constant"][group]-ref
                n24,n16,nc,nd=[float(np.linalg.norm(v)) for v in (grid24,grid16,coll16,const)]
                rows.append(dict(case=case,band=band,group=group,grid24_vs_32_sigma=n24/unit,
                                 grid16_vs_32_sigma=n16/unit,coll16_vs_32_sigma=nc/unit,
                                 constant32_sigma=nd/unit,dispersion_over_24_32=nd/n24,
                                 ratio24_16=n24/n16,
                                 cos24_16=float(np.vdot(grid24,grid16).real/(n24*n16)),
                                 cos24_coll16=float(np.vdot(grid24,coll16).real/(n24*nc))))
    save_table(OUT/"b_check_reference.csv",rows)
    summary=[]
    for band in ("narrow","wide"):
        for group in ("coded","h1","h2","h12"):
            match=[r for r in rows if r["band"]==band and r["group"]==group]
            assert len(match)==4
            summary.append(dict(band=band,group=group,
                                gt1=sum(r["dispersion_over_24_32"]>1 for r in match),
                                gt2=sum(r["dispersion_over_24_32"]>2 for r in match),
                                **{"median_"+k:float(np.median([r[k] for r in match]))
                                   for k in list(rows[0])[3:]}))
    contract.write_json(OUT/"b_check_reference.json",dict(summary=summary,
                        wall_s=perf_counter()-start,cpu_s=process_time()-cpu))
    for row in summary:
        print(row["band"],row["group"],row["gt1"],row["gt2"],
              *(round(row[k],3) for k in list(row)[4:]))


if __name__=="__main__":
    main()
