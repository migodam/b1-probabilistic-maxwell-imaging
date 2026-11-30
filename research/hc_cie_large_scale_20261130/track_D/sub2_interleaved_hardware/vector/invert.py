"""Blind joint physical inversion. Inputs are regenerated noisy reads and public geometry."""
import json
import os

from d2_vector import (
    CONFIG, LAYOUTS, ROOT, SIGMA, SURFACES, family_operators, np, perf_counter, process_time,
    save_npz, torch, write_json
)
# Reuse, without modifying, the Track 4 original-field real-box optimizer.
from online import RULE, fit

for name in ("maxls","ftol","gtol","solve_tol"):
    assert CONFIG["inverse"][name] == RULE[name]


def run():
    wall,cpu=perf_counter(),process_time()
    model,maps,_=family_operators(CONFIG["coarse_n"])
    prep=perf_counter()-wall
    x0=np.full(model.N,CONFIG["inverse"]["initial_chi"])
    w=np.eye(16)
    manifest=[]
    resume_count=0
    resume=os.environ.get("D2_RESUME")=="1"
    for index in CONFIG["objects"]:
        surfaces=SURFACES if index%2==0 else SURFACES[::-1]
        layouts=LAYOUTS if index%2==0 else LAYOUTS[::-1]
        for surface in surfaces:
            for layout in layouts:
                name=f"{surface}_{layout}_{index:02d}"
                path=ROOT/"acquisition"/"online"/f"{name}.npz"
                with np.load(path) as acquisition:
                    assert int(acquisition["material_id"])==index
                    assert str(acquisition["surface"])==surface and str(acquisition["layout"])==layout
                    sigma=float(acquisition["noise_rms"])
                    y=acquisition["Y"]
                assert sigma==SIGMA and y.shape==(32,16)
                model.E,model.S=maps[surface,layout]
                result=ROOT/"online"/f"{name}.npz"
                ledger=ROOT/"online"/f"{name}.json"
                if resume and result.exists() and ledger.exists():
                    with np.load(result) as prediction:
                        assert np.array_equal(prediction["incoming_Y"],y)
                        chi=prediction["chi"]
                    info=json.loads(ledger.read_text())
                    resume_count+=1
                else:
                    if model.E.is_cuda:
                        torch.cuda.reset_peak_memory_stats()
                    chi,info=fit(model,y,w,sigma,x0.copy(),CONFIG["inverse"]["accepted_cap"])
                    if model.E.is_cuda:
                        info["peak_cuda_allocated_mib"]=torch.cuda.max_memory_allocated()/2**20
                    save_npz(result,chi=chi,material_id=index,surface=surface,layout=layout,
                             incoming_Y=y)
                    write_json(ledger,info)
                manifest.append(dict(file=f"{name}.npz",shape=list(chi.shape),
                                     material_id=index,surface=surface,layout=layout))
                print(f"D2 vector {name} {info['nit']} accepted {info['cost']['wall_s']:.3f}s",flush=True)
    write_json(ROOT/"online"/"cohort_seal.json",
               dict(receipt="All declared predictions written",cases=manifest,count=len(manifest)))
    write_json(ROOT/"online"/"cost.json",dict(
        device=str(model.E.device),device_name=torch.cuda.get_device_name() if model.E.is_cuda else "CPU",
        pytorch=torch.__version__,cuda=torch.version.cuda,prep_wall_s=prep,
        accepted_cap=CONFIG["inverse"]["accepted_cap"], accepted_checkpoints_reused=resume_count,
        incoming_noise_rms=SIGMA,wall_s=perf_counter()-wall,cpu_s=process_time()-cpu))


if __name__=="__main__":
    run()
