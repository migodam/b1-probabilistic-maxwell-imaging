"""Original-wave prediction only. Neither nominal geometry nor held waveforms are read."""
from contract import (np, OUT, ONLINE, TARGETS, METHODS, Calibration,
                      HI, TONES, perf_counter)
from streamed import ReadoutState
import argparse
import json
from time import process_time
from fresnel_dbim import FresnelDBIM, FresnelPorts, save_predictions


def fine(f, keys, x, cal):
    """Original 48³ readout with virtual receiver solve, streaming transmit columns.

    FresnelPorts uses a plane wave for each (tx az, tx polar, tx pol). Assemble
    only 9 such columns per chunk, evaluating both TP and the PP leakage term.
    The dummy keys construct columns, without inserting any missing measurement.
    """
    geom = cal.geometry(len(x),.16)
    rx_angles,ri = np.unique(keys[:,3],return_inverse=True)
    dummy = np.tile(keys[:1],(len(rx_angles),1))
    dummy[:,3] = rx_angles
    if not np.any(x):
        return np.zeros(len(keys),dtype=np.complex128),0.,{}
    back = ReadoutState(f,geom)
    curr = np.empty((len(rx_angles),3*len(x)**3),np.complex128)
    rho = 0.
    for off in range(0,len(rx_angles),4):
        ports = FresnelPorts(geom,dummy[off:off+4],np,np.complex128)
        assert np.array_equal(ports.rx_keys,rx_angles[off:off+4])
        result,local = ports._solve(back,x,ports.rx_incident,ports.rx_ids,1.e-5)
        rho = max(rho,local)
        curr[off:off+4] = result.current.reshape(len(ports.rx_keys),-1)
        scale = ports.rx_scale
        del result,ports
    if not np.isfinite(curr).all():
        raise ArithmeticError("Non-finite current")
    source,ti = np.unique(keys[:,1:3],axis=0,return_inverse=True)
    rectangle = np.empty((2,len(rx_angles),len(source)),np.complex128)
    for pol in (0,1):
        for off in range(0,len(source),9):
            cols = source[off:off+9]
            sel = np.tile(keys[:1],(len(cols),1))
            sel[:,1:3],sel[:,4] = cols,pol
            basis = FresnelPorts(geom,sel,np,np.complex128)
            assert np.array_equal(basis.tx_keys[:,:2],cols)
            rectangle[pol,:,off:off+9] = scale*(curr @ basis.tx_incident.reshape(len(cols),-1).T)
            del basis
    wave = cal.by_frequency[f].map_wave(rectangle[1,ri,ti],keys[:,4],rectangle[0,ri,ti])
    return wave,rho,back.counts


def evaluate(case,method,protocol,n):
    folder = OUT/protocol/case/method
    receipt = folder/f"readout{n}.json"
    if receipt.exists():
        return
    if not (folder/"fit.json").is_file():
        raise ValueError("Material must have been sealed")
    with np.load(folder/"training.npz",allow_pickle=False) as z:
        material = z["material"].astype(np.float64)
    if not np.all((material[0]>=0)&(material[0]<=7)) or np.any(material[1]):
        raise ValueError("Invalid real candidate")
    if protocol=="main":
        with np.load(ONLINE/f"{case}_predict_keys.npz",allow_pickle=False) as z:
            assert set(z.files)=={"keys"}
            design = z["keys"]
    else:
        if n!=24:
            raise ValueError("Angular diagnostic has no 48³ readout")
        with np.load(OUT/"split"/f"{case}.npz",allow_pickle=False) as z:
            design = z["design"]
    if n==48:
        design = design[(design[:,4]==1)&np.isin(design[:,0],HI)]
        for axis in (1,2,3):
            material = np.repeat(material,2,axis=axis)
    pred = np.empty(len(design),dtype=np.complex128)
    cal = Calibration.load(ONLINE/"calibration.json")
    records = []
    print(f"Readout {protocol}/{case}/{method}/{n}",flush=True)
    for f in map(int,np.unique(design[:,0])):
        which = design[:,0]==f
        keys = design[which]
        target = folder/f"p{n}_{f}.npz"
        if not target.exists():
            if n==48 and (OUT/"PAUSE48").exists():
                print("Paused before",case,method,f,flush=True)
                raise SystemExit(75)
            begin,cpu = perf_counter(),process_time()
            if n==48:
                values,rho,ledger = fine(f,keys,material[0],cal)
            else:
                model = FresnelDBIM(cal.geometry(24,.16),cal,ReadoutState,dtype=np.complex128)
                values,meta = model.predict(material,keys,enforce_contract=protocol=="main")
                rho = float(meta[0]["original_vie_residual_max"])
                ledger = model.backends[f].counts if f in model.backends else {}
                del model
            duration = perf_counter()-begin
            info = dict(MHz=f,residual=float(rho),n=len(keys),seconds=duration,cpu_seconds=process_time()-cpu,
                        ledger=ledger)
            with target.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(stream,keys=keys,waveform=values,info=json.dumps(info,allow_nan=False))
            target.with_suffix(".part").replace(target)
            print(f"{case}/{method} {n} {f} {duration:.2f} s rho={rho:.2g}",flush=True)
        with np.load(target,allow_pickle=False) as z:
            assert np.array_equal(z["keys"],keys)
            pred[which] = z["waveform"]
            item = json.loads(str(z["info"]))
            assert item["residual"]<=1e-5
            records.append(item)
    save_predictions(folder/f"prediction{n}.npz",design,pred)
    record = dict(grid=n,case=case,method=method,protocol=protocol,n=len(pred),
                  max_residual=max(r["residual"] for r in records),
                  seconds=sum(r["seconds"] for r in records),tones=records)
    tmp = receipt.with_suffix(".part")
    tmp.write_text(json.dumps(record,allow_nan=False)+"\n")
    tmp.replace(receipt)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol",choices=("main","angles"))
    p.add_argument("case",choices=TARGETS)
    p.add_argument("method",choices=METHODS)
    p.add_argument("grid",type=int,choices=(24,48))
    a = p.parse_args()
    evaluate(a.case,a.method,a.protocol,a.grid)
