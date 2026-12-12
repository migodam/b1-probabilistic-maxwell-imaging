"""Same-grid solver controls on two complete 18-RHS probe systems."""
import fine
from fine import *
from block import BlockFixture
from contract import take_upper

def replay_probe(folder,dest,n,f,solver):
    name="eccentric_core_shell"
    run=folder if n==24 else folder/"ref32"
    idx=FREQUENCIES.index(f)
    with np.load(run/"legal"/"design.npz") as conf:
        codes=conf["codes"]
        empty=conf["background_s"][idx]
    with np.load(run/"vault"/(name+"_high.npz")) as archive:
        baseline=archive["fine_s"][idx]
        x=archive["x_fine"]
        gamma=load_states(codes,f,archive["tolerance"])
    reference=json.loads((run/"vault"/(name+"_high_audit.json")).read_text())["true_solver"][idx]
    fine.CheckedFixture=BlockFixture
    x2,new,blank,rec=solve_one(dest/f"n{n}",n,name,f)
    assert np.array_equal(x,x2)
    assert np.allclose(blank[:16,:16],empty)
    def coded_view(s):
        return take_upper(coded(s[:16,:16],gamma))
    def probe_view(s):
        return held_probe_response(s,gamma).ravel()
    def rel(view,bg):
        return float(np.linalg.norm(view(new)-view(baseline)) /
                     np.linalg.norm(view(baseline)-(view(blank) if bg else 0)))
    return dict(grid=n,f_GHz=f,target=name+"_high",solver_reference=solver,
                solver_replay="block_Arnoldi",rhs=18,x_identical=True,
                reference_VIE=reference["max_original_residual"],replay_VIE=rec["max_original_residual"],
                reference_green_rhs=reference["ledger"]["green_apply_rhs"],
                reference_MPS_audit_rhs=reference["ledger"].get("mps_cpu_c128_audit_rhs",0),
                replay_green_rhs=rec["ledger"]["green_apply_rhs"],
                reference_cpu_s=reference["cpu_s"],reference_wall_s=reference["wall_s"],
                replay_cpu_s=rec["cpu_s"],replay_wall_s=rec["wall_s"],
                S16_raw_rel=rel(lambda s:s[:16,:16],False),
                coded_raw_rel=rel(coded_view,False),coded_contrast_rel=rel(coded_view,True),
                probe_raw_rel=rel(probe_view,False), probe_contrast_rel=rel(probe_view,True))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=OUTPUT)
    p.add_argument("--dest",type=Path,default=OUTPUT/"solver_replay")
    p.add_argument("--summary",type=Path,default=HERE/"solver_replay.json")
    a=p.parse_args()
    rows=[]
    for n,f,solver in [(24,3.6,"CPU_expanded"),(32,2.4,"MPS_active")]:
        row=replay_probe(a.source,a.dest,n,f,solver)
        print(json.dumps(row),flush=True)
        rows.append(row)
        write_json(a.summary,rows)
