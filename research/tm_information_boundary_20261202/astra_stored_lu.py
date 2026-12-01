"""Check the archived actual-reading witness with a direct LU and an inward noise-ball perturbation."""
from time import process_time,perf_counter
import numpy as np
from physics import TMOperator
from experiment_io import ARTIFACT,HERE,load_observation,save_record,save_arrays


def run():
    q=np.load(HERE/'astra_stored_pair.npz')
    case='tm04__d1p0__a90__n25'
    obs=load_observation(ARTIFACT,case)
    op=TMOperator(144,obs.width,obs.k,obs.tx,obs.rx,obs.radius_rx,obs.loss,quadrature='deconvolved',
                  rtol=1.e-10,dense_limit=8000,receiver_order=4)
    sq=lambda t:float(np.vdot(t,t).real)
    m=np.array(q['m1']).ravel()
    st=op.state(m)
    wall,cpu=perf_counter(),process_time()
    f0=q['base_clean']
    y=q['archived_y']
    true_norm=sq(f0)
    r=obs.noise_radius
    strong=q['strong'].ravel()
    x,z=op.centers.T
    labels=np.searchsorted(np.linspace(-.52,.52,6)[1:-1],x)+5*np.searchsorted(np.linspace(-.52,.52,6)[1:-1],z)
    directions=np.stack([strong*(labels==j) for j in range(25) if np.sum(strong*(labels==j))>5],axis=1)
    J=np.stack([op.jvp(st,d).ravel() for d in directions.T],axis=1)
    eq=np.stack([2*(st.data.ravel().conj()@J).real/true_norm,
                 2*((st.data-y).ravel().conj()@J).real/r**2])
    adjustment=np.linalg.lstsq(eq,np.array([1-sq(st.data)/true_norm,(1-1e-6)**2-sq(st.data-y)/r**2]),rcond=1e-12)[0]
    interior=m+directions@adjustment
    inside=op.state(interior,need_rx=False)
    base=op.state(q['m0'],need_rx=False)
    exact=st.data
    record=dict(obs_id=case,side=144,rtol=op.rtol,LU_state_error=st.linear_error,
                exact_sphere_LU_over_GMRES_field=np.linalg.norm(exact-q['alternate_clean'])/np.linalg.norm(exact),
                original_LU_over_stored_field=np.linalg.norm(base.data-f0)/np.linalg.norm(f0),
                LU_clean_norm_ratio=np.linalg.norm(exact)/np.sqrt(true_norm),
                LU_observed_residual_over_r=np.linalg.norm(exact-y)/r,
                base_LU_observed_residual_over_r=np.linalg.norm(base.data-y)/r,
                interior_clean_norm_ratio=np.linalg.norm(inside.data)/np.sqrt(true_norm),
                interior_residual_over_r=np.linalg.norm(inside.data-y)/r,
                interior_weak_rms_gap=np.sqrt(np.dot(q['weak'].ravel(),(interior-q['m0'].ravel())**2)/q['weak'].sum()),
                interior_min=interior.min(),interior_max=interior.max(),max_delta_from_sphere=np.max(abs(interior-m)),
                residual_Jacobian_singular_values=np.linalg.svd(eq,compute_uv=False).tolist(),
                counts=dict(op.counts),additional_check_cpu=process_time()-cpu,additional_check_wall=perf_counter()-wall)
    save_arrays(HERE/'astra_stored_lu.npz',m_interior=interior.reshape(144,144),inside=inside.data,exact=st.data,base=base.data)
    save_record(HERE/'astra_stored_lu.json',record)
    print(record,flush=True)
if __name__=='__main__':
    run()
