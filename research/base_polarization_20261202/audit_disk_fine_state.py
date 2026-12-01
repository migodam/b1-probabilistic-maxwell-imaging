"""Calibrate the fine-grid port and interior electric state against cylinder harmonics."""
import argparse
import json
from pathlib import Path

import numpy as np
from analytic_audit import disk_interior, disk_ports
from fine import Fine, sample_fields
from materials import K, acquisition


def relative(estimate, reference):
    return float(np.linalg.norm(estimate-reference) / np.linalg.norm(reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reproduced_review') / (Path(__file__).stem + '.json'))
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    center = np.array([.11,-.09])
    radius, eps = .38, 6.4
    theta, rx, rxp, *_ = acquisition()
    theta = theta[[2,5,8]]
    a = (.5+np.arange(105)) * 2*np.pi/105
    rays = np.column_stack((np.cos(a),np.sin(a)))
    # Equal-area rings in the homogeneous core, plus fixed physical depths below interface.
    rings = np.sqrt((.5+np.arange(8))/8)*(.85*radius)
    points = {'core': (center+rings[:,None,None]*rays).reshape(-1,2)}
    points.update({f'depth_{v:g}':center+(radius-v)*rays for v in (.04,.02,.01,.005)})

    def shape(x,y):
        return (1. + (eps-1.)*((x-center[0])**2+(y-center[1])**2 < radius**2),)

    rows=[]
    for pol in ('TM','TE'):
        ports = disk_ports(pol,K,rx,theta,radius,eps,center,rxp)
        exact={key:disk_interior(pol,K,xy,theta,radius,eps,center)[0] for key,xy in points.items()}
        for pitch in (73,109):
            op = Fine(pitch)
            total,scattered,diagnostic = op.solve_case(pol,theta,shape_fn=shape,samples=8)
            row=dict(pol=pol,pitch=pitch,ports_relative=relative(op.ports(pol,scattered,rx,rxp),ports),
                     reference_solve=diagnostic, electric_relative={})
            for key,xy in points.items():
                e,_ = sample_fields(pol,op.axis,total,xy,eps)
                row['electric_relative'][key]=relative(e,exact[key])
            rows.append(row)
            print(pol,pitch,row['ports_relative'],row['electric_relative'],flush=True)
    path=output
    path.write_text(json.dumps(dict(radius=radius,eps_r=eps,center=center.tolist(),source_angles=theta.tolist(),
                                    observations=rows),indent=2)+'\n')


if __name__=='__main__':
    main()
