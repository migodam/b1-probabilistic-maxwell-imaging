"""Partition *measured-channel* residuals after sealing, with no current labels."""
from contract import (np, HERE, OUT, ONLINE, OLD, TARGETS, METHODS, VIEW, Calibration, TONES)
from score import check_seals, read_npz, write_csv, LABELS, EVIDENCE
from fresnel_dbim import FresnelPorts


def energy(a):
    return float(np.vdot(a,a).real)


def main():
    check_seals()
    cal = Calibration.load(ONLINE/"calibration.json")
    all_rows = []
    for case in TARGETS:
        source = read_npz(ONLINE/f"{case}_fit.npz")
        pred = [read_npz(OUT/"main"/case/arm/"training.npz") for arm in METHODS]
        assert all(np.array_equal(source["keys"],p["keys"]) for p in pred)
        residual = np.stack([p["waveform"]-source["waveform"] for p in pred]+[source["waveform"]],axis=1)
        for f in TONES:
            match = source["keys"][:,0]==f
            keys,r = source["keys"][match],residual[match]
            # Construct the receive block using the original physical geometry.
            _,first = np.unique(keys[:,3],return_index=True)
            rxkeys = keys[first].copy()
            rxkeys[:,1:3] = keys[0,1:3]
            ports = FresnelPorts(cal.geometry(24,.16),rxkeys,np,np.complex128)
            H = ports.rx_scale*ports.rx_incident.reshape(len(first),-1)
            instrument = cal.by_frequency[f]
            # The calibrated model conjugates physical waveforms. Thus the
            # observed left singular vectors are conjugated in the same way.
            if instrument.conjugate_model:
                H = H.conj()
            gram = H @ H.conj().T
            _,src = np.unique(keys[:,1:3],axis=0,return_inverse=True)
            accum = np.zeros((3,len(METHODS)+1))
            ranks = []
            for j in np.unique(src):
                hit = src==j
                rx = np.searchsorted(ports.rx_keys,keys[hit,3])
                assert np.array_equal(ports.rx_keys[rx],keys[hit,3]) and len(set(rx))==len(rx)
                d,u = np.linalg.eigh(gram[np.ix_(rx,rx)])
                detected = d>.01*d[-1]
                weak = (d>d[-1]*len(rx)*np.finfo(float).eps)&~detected
                unknown = ~(detected|weak)
                ranks.append([int(np.sum(g)) for g in (detected,weak,unknown)])
                amp2 = abs(u.conj().T@r[hit])**2
                for k,mask in enumerate((detected,weak,unknown)):
                    accum[k] += amp2[mask].sum(axis=0)
            for k,method in enumerate((*METHODS,"data")):
                raw = energy(r[:,k])
                fractions = accum[:,k]/raw
                assert abs(fractions.sum()-1)<1.e-10
                all_rows.append(dict(target=LABELS[case],method=method,MHz=f,
                                     retained=int(np.sum(ranks,axis=0)[0]),weak=int(np.sum(ranks,axis=0)[1]),
                                     unresolved=int(np.sum(ranks,axis=0)[2]),raw_sq=raw,
                                     retained_sq=accum[0,k],weak_sq=accum[1,k],unresolved_sq=accum[2,k],
                                     observed_sq=energy(r[:,-1]),closure=abs(1-fractions.sum())))
    results = []
    for label in {r["target"] for r in all_rows}:
        for method in (*METHODS,"data"):
            rows = [r for r in all_rows if (r["target"],r["method"])==(label,method)]
            assert len(rows)==13
            sums = {k:sum(r[k] for r in rows) for k in ("retained","weak","unresolved","raw_sq",
                                                        "retained_sq","weak_sq","unresolved_sq","observed_sq")}
            total = sums["raw_sq"]
            info = {}
            for field in ("retained","weak","unresolved"):
                info[f"{field}_share"] = sums[field+"_sq"]/total
                info[f"{field}_normalized"] = sums[field+"_sq"]/sums["observed_sq"]
            results.append(dict(target=label,method=method,**sums,**info,
                                max_closure=max(r["closure"] for r in rows)))
    write_csv(EVIDENCE/"receiver_by_tone.csv",all_rows)
    write_csv(EVIDENCE/"receiver_partition.csv",sorted(results,key=lambda z:(z["target"],z["method"])))


if __name__=="__main__":
    main()
