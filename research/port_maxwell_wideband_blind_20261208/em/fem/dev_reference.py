"""Independent FEM data for the previously exposed two-ellipsoid development family."""
import argparse
import json
from pathlib import Path
import numpy as np
import ngsolve as ng
from blind_models import (make_array, select_array, apply_load, upper_indices, CENTER, WIDTH,
                         EPS_BACKGROUND, LOSS_TANGENT, frequency_for, SIGMA, passivity)
from phantoms import make_object, profile
from fem_reference import solve, tensor_cf

HERE=Path(__file__).resolve().parent

def smooth_profile(data):
    def evaluate(x,y,z,f):
        xyz=(x,y,z)
        remainder=1.
        out=0.*ng.Id(3)
        for center,radii,rotation,coefficient in zip(data["centers"],data["radii"],data["rotations"],data["contrast"]):
            r2=sum((sum((coord-ci)*v for coord,ci,v in zip(xyz,center,col))/r)**2
                    for col,r in zip(rotation.T,radii))
            u0=(1-r2)/.57
            u=ng.IfPos(u0,ng.IfPos(u0-1,1,u0),0)
            density=u**4*(35+u*(-84+u*(70-20*u)))
            out += (remainder*density)*tensor_cf(coefficient)
            remainder *= 1-density
        return ((1+1j*LOSS_TANGENT/f)*out).Compile()
    return evaluate

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--dev_index',type=int,default=0)
    arg.add_argument('--gap',type=float,default=.04)
    arg.add_argument('--block',default='T100')
    arg.add_argument('--order',type=int,default=1)
    arg.add_argument('--h',type=float,default=.24)
    arg.add_argument('--h_ports',type=float,default=.045)
    arg.add_argument('--h_target',type=float,default=.045)
    arg.add_argument('--half_width',type=float,default=.65)
    arg.add_argument('--top',type=float,default=.94)
    arg.add_argument('--pad',type=float,default=.44)
    arg.add_argument('--alpha',type=float,default=1.4)
    arg.add_argument('--threads',type=int,default=2)
    arg.add_argument('--out',type=Path,required=True)
    opts=vars(arg.parse_args())
    out=opts.pop('out')
    i=opts.pop('dev_index')
    gap=opts.pop('gap')
    block=opts.pop('block')
    f=frequency_for(block)
    array=select_array(make_array(gap),block)
    phantom=make_object(i,"dev")
    chi=smooth_profile(phantom)
    vals,metrics,mesh=solve(array,(CENTER-WIDTH/2,CENTER+WIDTH/2),chi,f,EPS_BACKGROUND,**opts)
    # Verify symbolic tensor against the original scalar-point material generator.
    xyz=np.vstack([CENTER,phantom["centers"],phantom['centers'][0]+[.051,.018,.012]])
    cf=chi(ng.x,ng.y,ng.z,f)
    actual=np.array([cf(mesh(*pt)) for pt in xyz]).reshape(-1,3,3)
    metrics.update(profile_max_abs=float(np.max(np.abs(actual-(1+1j*LOSS_TANGENT/f)*profile(xyz,phantom)))),
                   gap=gap,block=block,material=f'dev_{i:03d}')
    for name in ('full','drop_feedback','drop_cross'):
        vals[name]=apply_load(vals['z'],vals['dz'],array,block,name)[0]
    vals['empty_wave']=apply_load(vals['z'],0*vals['dz'],array,block)[0]
    metrics['physical_passivity']=passivity(vals['z']+vals['dz'],vals['full'])
    for g in ('co','cross',None):
        j,k=upper_indices(array,block,group=g)
        metrics[f'deletion_sigma_{g or "all"}']=float(np.sqrt(np.mean(abs((vals['drop_feedback']-vals['full'])[:,j,k])**2))/SIGMA)
    np.savez_compressed(out.with_suffix('.npz'),**vals)
    out.with_suffix('.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics),flush=True)

if __name__=='__main__': main()
