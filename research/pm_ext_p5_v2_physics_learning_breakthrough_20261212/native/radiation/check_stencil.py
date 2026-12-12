"""Optional floating-point check of nominal coefficients. No material, waves or field solve."""
from time import perf_counter,process_time,sleep
START,CPU=perf_counter(),process_time()
import csv, json, argparse, importlib.util, platform
from pathlib import Path
from itertools import product
import numpy as np
import scipy
from scipy.fft import next_fast_len
from bounds import HERE, FREQ, certificate

SOURCE=HERE.parents[2]/"port_maxwell_highres_3d_benchmark_20261211/physics.py"
spec=importlib.util.spec_from_file_location("nominal_fixture",SOURCE)
pm=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)
WAIT=0.


def pace():
    global WAIT
    delay=(process_time()-CPU)/.17-(perf_counter()-START)
    if delay>0.:
        t=perf_counter()
        sleep(delay)
        WAIT+=perf_counter()-t


def nominal(f):
    # Call only the three static assembly routines on the source's regular grid.
    m=pm.Fixture.__new__(pm.Fixture)
    m.n=24
    m.fine=True
    m.held=True
    m.freq=float(f)
    m.k=2*np.pi*m.freq/3
    m.side=pm.SIDE
    m.h=m.side/m.n
    assert m.side==1.25
    m.pad=next_fast_len(2*m.n-1)
    m.shape=(m.n,)*3
    m.voxels=m.n**3
    m.port_points,m.port_polarizations=pm._port_modes(True)
    m.ports=len(m.port_points)
    assert m.ports==18
    centers=(np.arange(m.n)+.5-m.n/2)*m.h
    m.points=np.stack(np.meshgrid(centers,centers,centers,indexing="ij"),-1).reshape(-1,3)
    m.self_term=pm._galerkin_self(m.h,m.k)
    R=m.k**3/(6*np.pi)
    m.coupling=.72/R
    return m


def compare_stencil(m):
    stencil=m._make_stencil()
    assert stencil.dtype==np.complex64
    pace()
    offsets=np.arange(1-m.n,m.n)
    ix=offsets%m.pad
    pairs=stencil[(slice(None),)+np.ix_(ix,ix,ix)].transpose(1,2,3,0).astype(np.complex128)
    reverse=pairs[::-1,::-1,::-1,:]
    asym=float(abs(pairs-reverse).max())
    # Full Hermitian imaginary part in the case of unequal opposite offsets.
    imag=(pairs-reverse.conj())/(2j)
    factors=np.array([1,2,2,1,2,1])
    def fro(a):return np.sqrt((factors*abs(a)**2).sum(axis=-1))
    row=float(fro(pairs).sum())
    error=0.
    near=0.
    diagonal=0.
    nodes=np.array(list(product([-1,1],repeat=3)))/np.sqrt(6)
    yz=np.stack(np.meshgrid(offsets,offsets,indexing="ij"),-1)
    for i,x in enumerate(offsets):
        r=np.concatenate((np.full(yz.shape[:2]+(1,),x),yz),axis=2)
        ideal=np.zeros_like(imag[i].real)
        for shift in nodes:
            tensor=pm.dyadic(m.h*(r+shift),m.k).imag
            ideal+=tensor[...,pm._COMPONENTS[0],pm._COMPONENTS[1]]*(m.h**3/8)
        difference=fro(imag[i]-ideal)
        band=abs(r).max(axis=2)
        error+=difference.sum()
        near+=difference[(band<=2)&(band>0)].sum()
        diagonal+=difference[band==0].sum()
        if i%8==7:pace()
    return dict(stencil_dtype=str(stencil.dtype),offsets=int(len(offsets)**3),paired_asym_max=asym,
                full_block_fro_sum=row,negative_gram_majorant=float(error),
                near_fro_sum=float(near),self_fro=float(diagonal),far_fro_sum=float(error-near-diagonal))


def compare_ports(m):
    R=m.k**3/(6*np.pi)
    B=m._make_incident()
    b32=B.astype(np.complex64)
    M=m.h**1.5*np.linalg.norm(B.ravel())
    discrepancy=m.h**1.5*np.linalg.norm((B-b32).ravel())
    Z=m._background_impedance(R)
    re=(Z+Z.conj().T)/2
    lr=float(np.linalg.eigvalsh(re)[0])
    dos=np.linalg.norm(np.maximum(abs(m.port_points)-m.side/2,0),axis=-1)
    pace()
    # Gaussian polar quadrature plus a uniform azimuth grid. This is a check only.
    z,w=np.polynomial.legendre.leggauss(36)
    phi=np.arange(88)*(2*np.pi/88)
    z,phi=np.meshgrid(z,phi,indexing="ij")
    q=np.sqrt(1-z*z)
    dirs=np.stack([q*np.cos(phi),q*np.sin(phi),z],axis=-1).reshape(-1,3)
    weights=(3*R/2)*np.repeat(w/176,88)
    C=np.cos(m.k*m.h*dirs/np.sqrt(12)).prod(axis=1)
    A=np.cos(m.k*m.h*dirs/np.sqrt(6)).prod(axis=1)
    axis=m.port_polarizations
    basis=axis[:,None,:]-(axis@dirs.T)[:,:,None]*dirs[None,:,:]
    phase=np.exp(1j*m.k*(m.port_points@dirs.T))
    digital=basis*phase[:,:,None]*np.sqrt(weights)[None,:,None]
    channels=digital.reshape(m.ports,-1)
    gram=channels@channels.conj().T
    gapz=float(abs(.13*np.eye(m.ports)+m.coupling*gram-re).max())
    # One off-center volume coordinate for the B quadrature, all 18 polarizations.
    pos=(4,10,19)
    point=m.points[np.ravel_multi_index(pos,m.shape)]
    modulated=np.cos(m.k*((m.port_points-point)@dirs.T))*(weights*C)[None,:]
    formula=(basis*modulated[:,:,None]).sum(axis=1)
    gapb=float(abs(formula-B[(slice(None),slice(None))+pos].imag).max())
    return dict(port_min_distance=float(dos.min()),scaled_B_fro=float(M),
                scaled_B_cast_gap=float(discrepancy),background_H_min=lr,
                background_symmetry=float(abs(Z-Z.T).max()),angular_BG_error=gapz,
                angular_B_error=gapb,angular_A_min=float(A.min()),
                angular_port_excess=float(abs(C*C/A-1).max()))


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    pace()
    for f in FREQ:
        m=nominal(f)
        row=dict(f_GHz=float(f),**compare_stencil(m),**compare_ports(m))
        cert=certificate(f)
        assert row["angular_BG_error"]<1.e-10 and row["angular_B_error"]<1.e-9
        assert row["angular_port_excess"]<float(cert["port_factor_excess_hi"])
        assert row["scaled_B_fro"]<1200. and row["full_block_fro_sum"]<663.
        assert row["scaled_B_cast_gap"]<float(cert["scaled_B_cast_error_per_side_hi"])
        assert row["negative_gram_majorant"]<float(cert["negative_part_G_hi"])+float(cert["G_cast_error_hi"])
        rows.append(row)
        print(row,flush=True)
        pace()
    with (out/"stencil.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    elapsed,used=perf_counter()-START,process_time()-CPU
    info=dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
              scipy=scipy.__version__,wall_s=elapsed,cpu_s=used,governor_s=WAIT,cores=used/elapsed,
              fixture_evaluations=0,material_files_opened=0)
    (out/"clock.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    run(p.parse_args().out)
