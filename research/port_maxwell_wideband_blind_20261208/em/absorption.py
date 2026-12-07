"""Development diagnostic of model error absorbed by changes in material."""

import argparse
import json
from pathlib import Path

import numpy as np

from acquisition import make_fixture
from blind_models import Chart, OBS_BLOCKS, SIGMA, apply_load, make_array, upper_indices


def values(fixture, block, material, chart_id, arm):
    chart = Chart(fixture.points,chart_id)
    z = chart.evaluate(material,fixture.frequency)
    dz, electric, error, _ = fixture.state(z,tolerance=1e-9)
    directions = chart.jacobian(material,electric,fixture.h,fixture.frequency)
    alternate, tangent = apply_load(fixture.background,dz,fixture.array,block,arm,directions)
    full,_ = apply_load(fixture.background,dz,fixture.array,block)
    i,j = upper_indices(fixture.array,block)
    diff = (alternate-full)[:,i,j].ravel()/SIGMA
    jac = np.moveaxis(tangent[:,:,i,j],1,-1).reshape(-1,chart.dim)/SIGMA
    return np.r_[diff.real,diff.imag], np.vstack([jac.real,jac.imag]), error


def run(args):
    result = []
    with np.load(args.prediction) as data:
        material = data["material"]
        variant = str(data["chart"]) if "chart" in data else "centered"
    array = make_array(.025)
    traces = {block: values(make_fixture(args.n,array,block,"pulse"),block,material,variant,args.arm)
              for block in OBS_BLOCKS}
    f = np.concatenate([traces[key][0] for key in OBS_BLOCKS[:3]])
    j = np.vstack([traces[key][1] for key in OBS_BLOCKS[:3]])
    left, sigma, right = np.linalg.svd(j,full_matrices=False)
    for ridge in (.2,2.,20.):
        step = -(right.T*((sigma/(sigma**2+ridge)))) @ (left.T@f)
        record = {"ridge":ridge,
                  "projection_degrees_of_freedom":float(np.sum(sigma**2/(ridge+sigma**2))),
                  "step_relative_l2":float(np.linalg.norm(step)/np.linalg.norm(material)),
                  "initial_training_nuisance_sigma":float(np.linalg.norm(f)/np.sqrt(len(f)/2)),
                  "unexplained_training_nuisance_sigma":float(np.linalg.norm(f+j@step)/np.sqrt(len(f)/2))}
        for name in ("H1","H2"):
            hold,jh,err = traces[name]
            record[name] = {"initial_sigma":float(np.linalg.norm(hold)/np.sqrt(len(hold)/2)),
                            "after_linear_training_compensation_sigma":float(np.linalg.norm(hold+jh@step)/np.sqrt(len(hold)/2)),
                            "original_equation_residual":float(err)}
        result.append(record)
    args.out.write_text(json.dumps(
        {"development_only":True,"arm":args.arm,"n":args.n,"chart":variant,"traces":result},indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--n",type=int,default=10)
    parser.add_argument("--arm",choices=["drop_feedback","drop_cross"],default="drop_feedback")
    run(parser.parse_args())
