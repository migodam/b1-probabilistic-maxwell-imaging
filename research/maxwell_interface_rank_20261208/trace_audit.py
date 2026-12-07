"""Independent cut-grid and pointwise transmission audit on a public non-sphere."""

import argparse
import json
from pathlib import Path

import numpy as np

from cut_trace import cut_surface
from trace_maxwell import Transmission, radial, trace_grid
from vector_data import K, POSITIONS, SIGMA, polar_modes, port_map
from vector_reference import mfs_response


def jumps(model, probes, surfaces):
    basis=probes.basis
    width=2*model.m
    out=[]
    for i,surface in enumerate(surfaces):
        e,h=[],[]
        q=K*surface.r
        for j,(region,outgoing,reference) in enumerate(model.field_blocks):
            if region not in (i,i+1):
                continue
            index=model.index[region]
            value,prime=radial(basis.ell,q*index,outgoing)
            z0,dz0=radial(basis.ell,np.array([K*reference]),outgoing)
            scale=1/np.maximum(abs(z0[0])+abs(dz0[0]),1e-200)
            value,prime=value*scale,prime*scale
            radial_n=(np.sqrt(basis.ell*(basis.ell+1))[None]*basis.y*value/(q*index)[:,None])
            mm=-value[:,None,:]*basis.b
            nn=(prime+value/(q*index)[:,None])[:,None,:]*basis.a
            m,n=np.split(model.coefficients[j*width:(j+1)*width],2)
            e.append([region,mm @ m+nn @ n,radial_n @ n])
            h.append([region,-1j*index*(nn @ m+mm @ n),-1j*index*(radial_n @ m)])
        if i==0:
            phys=model.centre[None]+surface.r[:,None]*basis.direction
            phase=np.exp(1j*K*(phys @ model.tx.T))
            for target,d in ((e,model.tx_pol),(h,np.cross(model.tx,model.tx_pol))):
                target.append([0,(basis.frame @ d.T)*phase[:,None,:],(basis.direction @ d.T)*phase])

        def defects(entries,electric):
            jumps_t=np.zeros_like(entries[0][1]); jumps_n=np.zeros_like(entries[0][2])
            norm_t=np.zeros_like(entries[0][1]); norm_n=np.zeros_like(entries[0][2])
            for j,t,r in entries:
                coeff=model.index[j]**2 if electric else 1.
                sign=1 if j==i else -1
                projected_t=t+surface.slope[:,:,None]*r[:,None,:]
                projected_n=coeff*(r-np.einsum('qts,qt->qs',t,surface.slope))
                jumps_t+=sign*projected_t
                jumps_n+=sign*projected_n
                if j==i:
                    norm_t+=projected_t
                    norm_n+=projected_n
            factor=probes.weight*surface.r**2
            return [float(np.linalg.norm(jumps_t*np.sqrt(factor)[:,None,None])/
                          np.linalg.norm(norm_t*np.sqrt(factor)[:,None,None])),
                    float(np.linalg.norm(jumps_n*np.sqrt(factor)[:,None])/
                          np.linalg.norm(norm_n*np.sqrt(factor)[:,None]))]
        out.append(dict(e_t_d_n=defects(e,True),h_t_b_n=defects(h,False)))
    return out


def audit(out):
    centre=np.array([-.033,.024,.014]); radius=.164
    shape=np.array([.067,-.049,.034,.024,-.010,.071])
    epsilon=9.2+.27j
    tx,p=polar_modes(POSITIONS)
    geometry=dict(form='star',r=radius,modes=shape.tolist())
    independent_a,receipt_a=mfs_response([geometry],[epsilon],centre,K,tx,p,-tx,p,poles=96)
    independent_b,receipt_b=mfs_response([geometry],[epsilon],centre,K,tx,p,-tx,p,poles=135)
    references=[port_map(v) for v in (independent_a,independent_b)]
    i,j=np.triu_indices(len(tx))

    def rms(x):
        return float(np.linalg.norm(x[i,j])/np.sqrt(len(i))/SIGMA)

    result=dict(reference_delta_sigma=rms(references[0]-references[1]),reference_receipts=[receipt_a,receipt_b],rows=[])
    for n in (16,24,32):
        for L in (5,8):
            grid=trace_grid(L)
            surface,*_=cut_surface(grid,centre,radius,shape,n)
            model=Transmission([surface],[epsilon],grid,K,centre,tx,p,-tx,p)
            saved=port_map(model.response)
            probes=trace_grid(L,2*L+16)
            surface,*_=cut_surface(probes,centre,radius,shape,n)
            result['rows'].append(dict(n=n,ell=L,projected_residual=model.residual(),
                                       wave_sigma=rms(saved-references[1]),
                                       independent_trace_jump=jumps(model,probes,[surface])[0]))
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    audit(parser.parse_args().output)
