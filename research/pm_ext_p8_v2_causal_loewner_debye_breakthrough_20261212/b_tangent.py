"""Independent finite differences along Debye, two-pole and time-constant directions."""
import os
for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
from time import perf_counter,process_time
import numpy as np
from b_model import BASE,EPS0,TAU,FREQ,HERE,Fixture,debye,contract,ensure_design

STEP=.01


def relative(estimate,reference):
    return float(np.linalg.norm(estimate-reference)/np.linalg.norm(reference))


def test(f,codes):
    model=Fixture(16,f,fine=True,held=True)
    g=contract.load_states(codes,f)
    x,y,z=model.points.T
    q=np.maximum(0.,1.-((x+.021)/.286)**2-((y-.028)/.277)**2-((z+.013)/.251)**2)
    strength=q*(.8+np.cos(5*x-3*y+7*z))
    w=2*np.pi*1e9*f
    theta=np.stack([BASE+1.6*q,16*q,.54*q])
    chi=debye(theta,f)/BASE-1
    s,j,cache,residual=model.evaluate(chi,jac=True)
    n_rhs_before = model.ledger["forward_solve_rhs"]
    _,jac=contract.coded(s[:16,:16],g,derivative=True)
    jet=jac@j[contract.UPPER]
    active=contract.ACTIVE
    passive=np.setdiff1d(np.arange(16),active)
    transfer=contract.load_transfer(s[:16,:16],active,g)
    factors=[6*strength,7*strength/(1-1j*w*TAU),.5j*strength/(w*EPS0),
             4*strength/(1-1j*w*8e-12)+5*strength/(1-1j*w*20e-12),
             theta[1]*(1j*w*TAU*strength)/(1-1j*w*TAU)**2]
    results=[]
    for k,parameter in enumerate(("eps_inf","delta","sigma","two_pole","tau")):
        differential=factors[k]/BASE
        expected=jet@differential
        dst=j@differential
        if k==0:
            # G is reciprocal. One linearized full field solve checks the port tangent independently.
            drhs=model._apply_green(cache["fields"]*differential.reshape(model.shape).astype(np.complex64))
            dt,_=model._field_solutions(chi,drhs,None)
            pol=(differential*cache["fields"].reshape(18,3,-1)+chi*dt.reshape(18,3,-1))
            dz=model.port_factor*(model._B128_t@pol.reshape(18,-1).T)
            direct=model._terminal(cache["impedance"],dz[:,:,None])[1][:,:,0]
            tangent_error=relative(direct,dst)
        from_modes=contract.take_upper(transfer.transpose(0,2,1)@dst[:16,:16]@transfer)
        left=np.eye(12)-g[:,:,None]*s[np.ix_(passive,passive)]
        rhs=g[:,:,None]*(dst[passive,:16]@transfer)
        dh=dst[16:,:16]@transfer+s[16:,passive]@np.linalg.solve(left,rhs)
        values=[]
        for sign in (-1,1):
            step=STEP*sign
            if k<3:
                trial=theta.copy()
                trial[k]+=step*strength*(6.,7.,.5)[k]
                eps=debye(trial,f)
            elif k==3:
                # Sum of two pole contributions plus the original 13 ps reference.
                eps=debye(theta,f)
                for tau,scale in ((8e-12,4.),(20e-12,5.)):
                    eps += step*strength*scale/(1-2j*np.pi*1e9*f*tau)
            else:
                eps=debye(theta,f,TAU*(1+step*strength))
            st=model.evaluate(eps/BASE-1)[0]
            values.append((contract.take_upper(contract.coded(st[:16,:16],g)),
                           contract.held_probe_response(st,g)))
        dw,dp=[(values[1][idx]-values[0][idx])/(2*STEP) for idx in (0,1)]
        results.append(dict(field=parameter,coded_rel=relative(dw,expected),probe_rel=relative(dp,dh),
                            chain_rel=relative(from_modes,expected)))
    assert n_rhs_before==18
    return dict(f_ghz=f,results=results,original_residual=residual,explicit_jet_error=tangent_error,
                ledger=dict(model.ledger))


def main():
    wall,cpu=perf_counter(),process_time()
    codes=ensure_design()
    rows=[test(f,codes) for f in FREQ]
    summary={key:max(z[key] for row in rows for z in row["results"])
             for key in ("coded_rel","probe_rel","chain_rel")}
    summary["explicit_jet_error"]=max(row["explicit_jet_error"] for row in rows)
    result=dict(rows=rows,summary=summary,centered_step=STEP,device="CPU",wall_s=perf_counter()-wall,
                cpu_s=process_time()-cpu)
    contract.write_json(HERE/"evidence/b_check_tangent.json",result)
    print(summary,result["wall_s"],result["cpu_s"])
    assert max(summary.values()) < 2e-3


if __name__=="__main__":
    main()
