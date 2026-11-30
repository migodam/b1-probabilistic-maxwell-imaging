"""Reproduce the reciprocal two-cell distinction between observed and unseen ports."""
import argparse
import json
from pathlib import Path

import numpy as np


def verify():
    diagonal,coupling=.25j,.125j
    green=np.array([[diagonal,coupling],[coupling,diagonal]])
    incident=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
    receiver=incident[:,0]

    def solve(material):
        direct=np.eye(2)-material[:,None]*green
        right=material[:,None]*incident
        current=np.linalg.solve(direct,right)
        actual=receiver@current
        low,high=material
        denominator=(1-diagonal*low)*(1-diagonal*high)-coupling**2*low*high
        analytical=np.array([
            (low+high+2*low*high*(coupling-diagonal))/(2*denominator),
            (low-high)/(2*denominator)])
        return actual, np.linalg.norm(direct@current-right)/np.linalg.norm(right), np.linalg.norm(actual-analytical)

    reference,_,_=solve(np.array([1.,3.]))
    short=np.array([1.01,3.03])
    alternate=np.array([3.,1.])
    def report(material):
        fit,residual,formula_error=solve(material)
        relative=np.abs(fit-reference)/np.abs(reference)
        difference=(material[1]-material[0])/19.5
        regularizer=1e-4*(difference**2+np.hypot(difference,.01)-.01)
        return dict(published_port_error=float(relative[0]),unseen_port_error=float(relative[1]),
                    phi=float(.5*relative[0]**2+regularizer),
                    state_residual=float(residual),formula_error=float(formula_error))
    baseline=report(short)
    candidate=report(alternate)
    if not (candidate["phi"]<baseline["phi"] and candidate["unseen_port_error"]>1.99):
        raise AssertionError((baseline,candidate))

    direction=np.array([.4,-.7])
    matrix=np.eye(2)-short[:,None]*green
    current=np.linalg.solve(matrix,short[:,None]*incident)
    derivative=receiver@np.linalg.solve(matrix,direction[:,None]*(incident+green@current))
    h=1e-3
    finite=(solve(short-2*h*direction)[0]-8*solve(short-h*direction)[0]
            +8*solve(short+h*direction)[0]-solve(short+2*h*direction)[0])/(12*h)
    derivative_error=np.linalg.norm(finite-derivative)/np.linalg.norm(derivative)
    if max(derivative_error,baseline["state_residual"],candidate["state_residual"],
           baseline["formula_error"],candidate["formula_error"])>=1e-9:
        raise AssertionError("Closed-form, original-state or directional-difference check failed")
    return dict(qualified=True,baseline=baseline,candidate=candidate,
                directional_difference_error=float(derivative_error),
                passive_eigenvalues=np.linalg.eigvalsh(green.imag).tolist())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    payload=json.dumps(verify(),indent=2)+"\n"
    if args.out:
        args.out.write_text(payload)
    print(payload,end="")
