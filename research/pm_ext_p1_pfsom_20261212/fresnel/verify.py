"""Algebra checks on a small public training block and a test-only weak contrast."""
from contract import OUT,HERE,ONLINE,np,Calibration,OriginalState
from fresnel_dbim import load_online,FresnelPorts,FresnelDBIM
from readout import fine
from cie3d import _ReceiverSubspace, _Fourier, fresnel_cie_block
from streamed import ReadoutState
import json


def compare(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1.e-30))


def checks():
    cal = Calibration.load(ONLINE/"calibration.json")
    keys,y,design = load_online(ONLINE,"target-01",cal)
    use = (keys[:,0]==4000)&(keys[:,1]==0)&(keys[:,2]<=60)
    g = cal.geometry(8,.16)
    ports = FresnelPorts(g,keys[use],np,np.complex128)
    back = OriginalState(4000,g)
    block = fresnel_cie_block(ports,y[use],cal.by_frequency[4000],
                              back.auxiliary,lambda a:back.auxiliary(a,True))
    rec = _ReceiverSubspace(block,np,np.complex128,.1)
    rng = np.random.default_rng(1212300)
    def rand(shape):
        return rng.standard_normal(shape)+1j*rng.standard_normal(shape)
    z,w = rand(block.incident.shape),rand(block.incident.shape)
    F = _Fourier((8,8,8),2,np)
    coeff = rand((len(F.indices),3,len(ports.tx_keys)))
    jd = np.zeros_like(z)
    pp = np.zeros_like(z)
    for j in range(len(ports.tx_keys)):
        rows = block.mask[:,j]
        u,s,vh = np.linalg.svd(block.receiver[rows],full_matrices=False)
        k = s>.1*s[0]
        jd[:,j] = vh[k].conj().T@((u[:,k].conj().T@block.observed[rows,j])/s[k])
        pp[:,j] = z[:,j]-vh[k].conj().T@(vh[k]@z[:,j])
    adjoint = compare(np.vdot(w,block.green(z)),np.vdot(block.green_adjoint(w),z))
    fourier = compare(np.vdot(w,rec.project(F.decode(coeff))),np.vdot(F.adjoint(rec.project(w)),coeff))
    x = .09*rng.random((8,8,8))
    rx = ports.physical(x,back,reciprocal=True)
    tx = ports.physical(x,back,reciprocal=False)
    trial = ReadoutState(4000,g)
    z0 = rand((1,3*8**3)).astype(np.complex64)
    pruned = compare(trial.green(z0),back.green(z0))
    assert pruned < 2e-6
    blind_keys = design[(design[:,0]==7500)&(design[:,4]==1)]
    small = .05*x
    tiled,tiled_rho,_ = fine(7500,blind_keys,small,cal)
    direct = FresnelDBIM(g,cal,OriginalState,dtype=np.complex128)
    baseline,_ = direct.predict(np.stack([small,np.zeros_like(small)]),blind_keys)
    tiled_error = compare(tiled,baseline)
    assert tiled_error < 5.e-5 and tiled_rho<=1.e-5
    result = dict(streamed_layout_relative=tiled_error,streamed_residual=tiled_rho,fp32_pruned=pruned,compiled=trial.action is not None,gram_vs_svd=compare(rec.dpcs(),jd),projection_vs_svd=compare(rec.project(z),pp),
                  green_adjoint=adjoint,projected_fft_adjoint=fourier,
                  direct_vs_reciprocal=compare(tx.waveform,rx.waveform),
                  max_original_residual=max(tx.residual_max,rx.residual_max))
    assert max(result[k] for k in ["gram_vs_svd","projection_vs_svd","green_adjoint",
                                    "projected_fft_adjoint"])<1.e-10
    assert result["direct_vs_reciprocal"]<5.e-5 and result["max_original_residual"]<=1.e-5
    d = HERE/"evidence"
    d.mkdir(exist_ok=True)
    (d/"operator_check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    checks()
