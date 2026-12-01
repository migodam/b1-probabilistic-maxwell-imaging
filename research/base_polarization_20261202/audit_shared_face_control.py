"""Relabel and reconstruct one fixed TE pulse solution without changing its optimizer."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from coarse import Coarse
from materials import FIELD_SOURCES, K, SIDE, acquisition, moments


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def shared_traces(d):
    """Arithmetic means of the two adjacent cell normal components.

    At the outside of the two-wavelength ROI retain the nearest interior cell.
    All internal faces occur once. Cell edge order is left, right, bottom, top.
    """
    ny,nx,_,ns=d.shape
    fx=np.empty((ny,nx+1,ns),dtype=complex)
    fy=np.empty((ny+1,nx,ns),dtype=complex)
    fx[:,0],fx[:,-1]=d[:,0,0],d[:,-1,0]
    fy[0],fy[-1]=d[0,:,1],d[-1,:,1]
    fx[:,1:-1]=.5*(d[:,:-1,0]+d[:,1:,0])
    fy[1:-1]=.5*(d[:-1,:,1]+d[1:,:,1])
    return np.stack((fx[:,:-1],fx[:,1:],fy[:-1],fy[1:]),axis=2)


def sample_rt0(faces,eps,xy):
    n=eps.shape[0]
    coord=(xy/SIDE+.5)*n
    ix,iy=np.floor(coord).astype(int).T
    t=coord[:,0]-ix
    s=coord[:,1]-iy
    edge=faces[iy,ix]
    dx=(1-t[:,None])*edge[:,0]+t[:,None]*edge[:,1]
    dy=(1-s[:,None])*edge[:,2]+s[:,None]*edge[:,3]
    d=np.stack((dx,dy),axis=1)
    return d/eps[iy,ix,None,None],d


def weighted(arr,weight):
    energy=np.square(abs(arr)).reshape(len(weight),-1).sum(axis=1)
    return float(np.sqrt(weight@energy))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    out=args.run/'review'
    theta,rx,rxp,txi,rxi=acquisition()
    wall,cpu=perf_counter(),process_time()
    results=[]
    n=24
    for shape in ('shell','corner_gap'):
        ident=f'bp2_20261202_{shape}_TE_pw18x36_train12x24_noise05'
        chi=moments(shape,n)['mean']
        eps=(1+chi).reshape(n,n)
        op=Coarse('TE',n,SIDE,K,theta,rx,rxp,method='pulse')
        rt0=Coarse('TE',n,SIDE,K,theta,rx,rxp,method='rt0')
        pulse=op.forward(chi)
        d=eps[:,:,None,None]*pulse.u.reshape(n,n,2,-1)
        u=d.reshape(pulse.u.shape)
        relabel_rhs=op.B+pulse.p+op.green(pulse.p)
        q=chi/(1+chi)
        relabel_p=np.repeat(q,2)[:,None]*u
        faces=shared_traces(d)
        flat=faces.reshape(-1,len(theta))
        p=rt0.law(chi)[:,None]*flat
        hypothetical=rt0.S@p
        with np.load(args.run/'offline'/f'{ident}.npz') as physical:
            clean=physical['clean']
        with np.load(args.run/'preflight'/f'{shape}_TE_fields.npz') as field_data:
            # Grid-face trace metric uses an independently stored list of actual
            # pixel interfaces, allowing the controlled variant to be compared.
            sites=field_data['grid_xy']
            normal=field_data['grid_normal']
        dx=faces[:,:-1,1]-faces[:,1:,0]
        dy=faces[:-1,:,3]-faces[1:,:,2]
        div=(faces[:,:,1]-faces[:,:,0]+faces[:,:,3]-faces[:,:,2])/(SIDE/n)
        stats=dict(shape=shape,relabel_D_eq_relative=relative(u,relabel_rhs),
                   relabel_P_law_relative=relative(relabel_p,pulse.p),
                   relabel_ports_relative=relative(op.S@relabel_p,pulse.y),
                   post_shared_face_internal_jump_max=float(max(abs(dx).max(),abs(dy).max())),
                   post_shared_face_divergence_over_kD=float(np.linalg.norm(div)/(K*np.linalg.norm(d))),
                   post_rt0_equation_defect_over_D=relative(rt0.B+rt0.green(p),flat),
                   pulse_all_port_relative=relative(pulse.y,clean),
                   post_rt0_density_readout_all_port_relative=relative(hypothetical,clean))
        xy_l,xy_r=sites-1e-8*normal,sites+1e-8*normal
        orig_l,orig_r=(op.sample(chi,pulse,xy)[1][:,:,FIELD_SOURCES] for xy in (xy_l,xy_r))
        orig_jump=np.einsum('ncs,nc->ns',orig_r-orig_l,normal)
        stats['pulse_grid_dn_rms']=float(np.sqrt(np.mean(abs(orig_jump)**2)))
        stats['trace_metrics']=[]
        with np.load(out/f'{shape}_TE_interface_grids.npz') as ref:
            for region in ('main','near_vertex'):
                points=ref[f'{region}_xy']
                normals=ref[f'{region}_normal']
                weights=ref[f'{region}_weight']
                minus,plus=points-(2/109)*normals,points+(2/109)*normals
                before=[op.sample(chi,pulse,xy) for xy in (minus,plus)]
                after=[sample_rt0(faces,eps,xy) for xy in (minus,plus)]
                for name,pair in [('original',before),('avg_faces',after)]:
                    row=dict(region=region,reconstruction=name)
                    for component,field in enumerate(('E','D')):
                        sig=np.stack([a[component][...,FIELD_SOURCES] for a in pair],axis=1)
                        truth=ref[f'{region}_109_{field}']
                        row[f'{field}_two_sides_relative']=weighted(sig-truth,weights)/weighted(truth,weights)
                        change=(sig[:,1]-sig[:,0])-(truth[:,1]-truth[:,0])
                        near=np.einsum('ncs,nc->ns',change,normals)
                        row[f'{field}_normal_two_point_error_rms_incident']=weighted(near,weights)/np.sqrt(weights.sum()*len(FIELD_SOURCES))
                    stats['trace_metrics'].append(row)
        assert stats['relabel_D_eq_relative']<1e-12 and stats['relabel_P_law_relative']<1e-12
        assert stats['relabel_ports_relative']<1e-12
        assert stats['post_shared_face_internal_jump_max']==0
        results.append(stats)
    receipt=dict(control='Fixed E pulse solve; only state labeling or arithmetic face reconstruction changes.',
                 wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
                 pulse_solves=2,rt0_solves=0,fine_solves=0,results=results)
    output=out/'shared_face_control.json'
    output.write_text(json.dumps(receipt,indent=2)+'\n')
    print(output.read_text())


if __name__=='__main__':
    main()
