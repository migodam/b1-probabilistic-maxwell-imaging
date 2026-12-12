"""Isolated CPU128 test on the smooth fixture. No actual submitted files are opened."""
from b_replay import CPU128, FREQ, RUN, HERE, GROUPS, contract, replay16, readout32, relative
from b_check import shape
from b_model import BASE, debye, CPUFixture
from subcell import prolong
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
import numpy as np


def main():
    t,c=perf_counter(),process_time()
    with np.load(RUN/"legal/design.npz",allow_pickle=False) as nominal:
        gamma=nominal["gamma"]
    with TemporaryDirectory(prefix="replay_synthetic_",dir=RUN/"checks") as work:
        test,stage,result=[Path(work)/(k+".npz") for k in ("synthetic","intermediate","output")]
        a,b,eps,orig=[],[],[],[]
        for f,g in zip(FREQ,gamma,strict=True):
            fixture=CPUFixture(16,f,fine=True,held=True)
            e=debye(shape(fixture),f).reshape(fixture.shape)
            eps.append(e)
            s,_,_,err=fixture.evaluate(e/BASE-1.)
            a.append(contract.coded(s[:16,:16],g))
            b.append(contract.held_probe_response(s,g))
            orig.append(err)
        eps=np.stack(eps)
        contract.write_npz(test,eps=eps,coded=a[:-1],h1=b[:-1],h2=a[-1],h12=b[-1])
        replay16(test,stage,[CPU128(16,f) for f in FREQ],gamma)
        readout32(test,stage,result,CPU128(32,FREQ[-1]),gamma)
        coarse=CPUFixture(32,FREQ[-1],held=True,fine=True)
        s,_,_,err=coarse.evaluate(prolong(eps)[-1]/BASE-1.)
        orig.append(err)
        ref32 = [contract.coded(s[:16,:16],gamma[-1]), contract.held_probe_response(s,gamma[-1])]
        with np.load(result,allow_pickle=False) as final,np.load(stage,allow_pickle=False) as mid:
            for key in mid.files:
                np.testing.assert_array_equal(mid[key],final[key])
            gaps=json.loads(str(final["differences"]))
            gaps.update({k+"_32_relative":relative(final[k],w) for k,w in zip(("h2","h12"),ref32)})
            audits=json.loads(str(final["replay_audit"]))+[json.loads(str(final["audit"]))]
            residual=max(a["max_original_residual"] for a in audits)
            assert residual<3e-6 and max(v for k,v in gaps.items() if k.endswith("relative"))<5e-5
            data=dict(test="smooth ellipsoid from b_check.shape",differences=gaps,
                      cpu64_original_residuals=orig,cpu128_audits=audits,wall_s=perf_counter()-t,
                      cpu_s=process_time()-c)
            contract.write_json(HERE/"evidence/b_check_replay_smoke.json",data)
            print(gaps,"residual",residual,"wall_s",data["wall_s"],flush=True)


if __name__=="__main__":
    main()
