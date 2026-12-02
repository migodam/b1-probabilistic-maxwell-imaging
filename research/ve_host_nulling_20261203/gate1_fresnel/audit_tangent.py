"""Check both exact discrete Fréchet tangents against centered physical perturbations."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from run_fresnel_gate1 import BANDS, HERE, Ports, _Timer, load, registry, virtual_ports


def check():
    rows = []
    rng = np.random.default_rng(20261203)
    for _, _, identifier in registry():
        host = load(HERE/"predictions"/identifier/"ve.npz")["host"]
        for frequency in BANDS:
            original = Ports(load(HERE/"online"/f"{identifier}__{frequency}.npz"))
            mixed, _ = virtual_ports([original], host, host > 0, _Timer(30., None))
            for mode, ports in (("all_observed", original), ("mixed", mixed[0])):
                _, field, effective, _ = ports.forward(host, tangent=True)
                direction = rng.normal(size=host.shape)
                tangent = np.where(ports.mask, effective @ (field * direction[:, None]), 0.)
                epsilon = 2.e-5
                high = ports.receive(ports.forward(host+epsilon*direction)[0])
                low = ports.receive(ports.forward(host-epsilon*direction)[0])
                error = np.linalg.norm(tangent-(high-low)/(2*epsilon))/np.linalg.norm(tangent)
                if error >= 1.e-6:
                    raise ArithmeticError(f"{identifier} {frequency} GHz {mode} mismatch {error:g}")
                rows.append(dict(id=identifier, frequency_GHz=frequency, mode=mode,
                                 relative_central_difference_error=float(error)))
    (HERE/"derivative_audit.json").write_text(json.dumps(rows, indent=2)+"\n")
    print("maximum centered derivative difference", max(v["relative_central_difference_error"] for v in rows))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        check()
