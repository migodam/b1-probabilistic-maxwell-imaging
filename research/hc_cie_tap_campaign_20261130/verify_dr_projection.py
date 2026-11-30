"""Check exact scalar constraints and the archived CPU projector on one public case."""
from pathlib import Path
import sys,json
import numpy as np
from scipy import linalg
import torch
from campaign_inputs import load_case
from physics_avl_cie import PhysicalContext
from repair_dr import FieldCurrentProjection,noise_radius

HERE=Path(__file__).resolve().parent


def rmsdiff(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


def verify():
    sys.path.insert(0,str(HERE.parents[1]/"research/delegated/max_struct_r1/r12_worktree/research/research_max_struct_r12/src"))
    from field_current import DenseFieldCurrentProjectors
    torch.set_num_threads(1)
    rng=np.random.default_rng(20261130)
    c=load_case("r13_fresh_0027",bundle=HERE/"stage1_online")
    ctx=PhysicalContext(c,device="cpu",dtype=torch.complex128)
    p=FieldCurrentProjection(ctx,c.delta)
    g=ctx.green0.dense().numpy()
    ref=DenseFieldCurrentProjectors(g,c.B,c.S,c.Y,c.delta,lower=c.lower,upper=c.upper,grouped_ports=True)
    x=.04*(rng.normal(size=c.B.shape)+1j*rng.normal(size=c.B.shape))
    q=c.B+.03*(rng.normal(size=c.B.shape)+1j*rng.normal(size=c.B.shape))
    tx,tq=torch.as_tensor(x),torch.as_tensor(q)
    xa,qa=[a.numpy() for a in p.affine(tx,tq)]
    xa0,qa0=ref.affine_ball(x,q)
    ca=[a.numpy() for a in p.material(tx,tq)]
    ca0=ref.material(x,q)
    scale=p.scale
    h=np.eye(c.n)+scale**2*g.conj().T @ g
    s=scale*c.S
    xu=linalg.solve(h,x+scale*g.conj().T@(q-c.B),assume_a="pos")
    r=s@xa-c.Y
    reg=h@(xa-xu)
    data=s.conj().T@r
    multiplier=-float((np.vdot(data,reg)/np.vdot(data,data)).real)
    kkt=float(np.linalg.norm(reg+multiplier*data)/np.linalg.norm(reg))
    errors=dict(propagation=rmsdiff(qa,c.B+scale*g@xa),
                NoiseBall=abs(float(np.linalg.norm(r)/c.delta)-1),
                KKT=kkt,real_material=max(rmsdiff(a,b) for a,b in zip(ca,ca0)))
    compare=dict(current=rmsdiff(xa,xa0),field=rmsdiff(qa,qa0),
                 archive_discrepancy=abs(float(np.linalg.norm(s@xa0-c.Y)/c.delta)-1))
    assert max(errors.values())<1e-9,errors
    radius,details=noise_radius(c,ctx.counts)
    return dict(status="PASS",case=c.id,errors=errors,archive_Gram_EVD=compare,
                public_tail_radius=radius,archive_radius=c.delta,tail_details=details,
                explicit_port_multiplier=multiplier,did_read_truth=False)


if __name__=="__main__":
    record=verify()
    (HERE/"verification/DR_PROJECTION_CPU.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))
