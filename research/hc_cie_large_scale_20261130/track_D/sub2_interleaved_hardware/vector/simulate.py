"""Synthetic 24^3 vector acquisitions. This isolated process alone reads fine materials."""
from d2_vector import (
    CONFIG, LAYOUTS, ROOT, SIGMA, SRAP, SURFACES, family_operators, np, npy,
    perf_counter, process_time, receipt, relative, save_npz, solve, stamp, t, write_json
)


def noise(i):
    rng = np.random.default_rng(CONFIG["noise_seed"]+i)
    return SIGMA/np.sqrt(2)*(rng.normal(size=(32,16))+1j*rng.normal(size=(32,16)))


def generate():
    wall,cpu = perf_counter(),process_time()
    model,maps,held = family_operators(CONFIG["fine_n"])
    prep_wall,prep_cpu=perf_counter()-wall,process_time()-cpu
    receipt_bank = {}
    out = ROOT/"acquisition"
    for index in CONFIG["objects"]:
        with np.load(SRAP/"sealed_truth"/f"{index:02d}.npz") as private:
            fine = private["chi24"]
        m=t(fine).real
        eps=noise(index)
        private_arrays={"noise":eps}
        row=receipt_bank[str(index)]={}
        start=stamp(model)
        hold_source,hold_recv=held
        current,cert=solve(model,m,hold_source)
        private_arrays["heldout"]=npy(hold_recv@current)
        row["heldout_simulation"]=dict(cost=receipt(model,start),cert=cert)
        for surface in SURFACES:
            for layout in LAYOUTS:
                key=f"{surface}_{layout}"
                name=f"{key}_{index:02d}"
                start=stamp(model)
                source,recv=maps[surface,layout]
                j,cert=solve(model,m,source)
                clean=npy(recv@j)
                save_npz(out/"online"/f"{name}.npz",Y=clean+eps,noise_rms=SIGMA,
                         surface=surface,layout=layout,material_id=index)
                private_arrays[f"clean_{key}"]=clean
                row[key]=dict(physical_solve_cert=cert,cost=receipt(model,start),
                              relative_noise=relative(clean+eps,clean),
                              unit_dipole_pulses=16,complex_training_reads=int(clean.size))
        save_npz(out/"private"/f"{index:02d}.npz",**private_arrays)
        print(f"fine synthetic acquisition object {index:02d}",flush=True)
    write_json(out/"cost.json",dict(
        prep_wall_s=prep_wall,prep_cpu_s=prep_cpu,rows=receipt_bank,
        wall_s=perf_counter()-wall,cpu_s=process_time()-cpu))


if __name__=="__main__":
    generate()
