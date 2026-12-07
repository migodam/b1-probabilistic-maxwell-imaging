"""Degree convergence of the sheet derivative against the full Maxwell transmission tangent."""

import json

import numpy as np
from thin_layer import (EXTRA, HERE, K, POSITIONS, Transmission, control_geometry, polar_modes,
                        port_map, templates, trace_grid, warped_interfaces)


def run():
    ph=control_geometry(2)
    c=np.asarray(ph["centre"])
    eps,core=[complex(*e) for e in ph["epsilon"]]
    rows=[]
    for degree in (6,8,10,12):
        grid=trace_grid(degree,rule=2*degree+5)
        outer,inner,gap,dgap=warped_interfaces(grid,ph,0.)
        dr=[(gap,(dgap-inner.slope*gap[:,None])/inner.r[:,None]),
            (np.zeros_like(gap),np.zeros_like(dgap))]
        for frequency,geometry in ((1.,POSITIONS),EXTRA["upper"]):
            tx,pol=polar_modes(geometry)
            def solve(surface,materials):
                return Transmission(surface,materials,grid,K*frequency,c,tx,pol,-tx,pol)
            single=solve([inner],[core])
            uv=templates(single,inner,gap)
            sheet=(eps-1)*uv[...,0]+(1-1/eps)*uv[...,1]
            pair=solve([outer,inner],[eps,core])
            dz=pair.tangent(dr,np.zeros(2),np.zeros(3))
            dw=port_map(pair.response,dz[...,None])[1][...,0]
            ix=np.triu_indices(len(dw))
            rel=np.linalg.norm((dw-sheet)[ix])/np.linalg.norm(dw[ix])
            row=dict(degree=degree,theta_rule=2*degree+5,quadrature_nodes=len(grid.weight),
                     frequency_ratio=frequency,raw_shape_derivative_gap=float(rel))
            rows.append(row)
            print(row,flush=True)
            (HERE/'template_accuracy.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    run()
