"""Offline recovery of the archived PEC capture channel and independent scoring split."""
from core import *

def prepare(out):
    out.mkdir(exist_ok=True,parents=True)
    contract=json.loads((SOURCE/'contract.json').read_text())
    assert contract['coarse_n']==6 and contract['fine_n']==12
    src=read(SOURCE/'legal.npz')
    hidden=read(SOURCE/'sealed.npz')
    with np.load(OLD/'evidence/legal_3d.npz') as a,np.load(OLD/'evidence/sealed_3d.npz') as b:
        noise=(a['p4_k60_raw']-b['p4_k60_before_noise'])/time_budget(4,60,65)['thermal_sigma']
    checks={}
    S=hidden['s_train_clean']
    tol=hidden['p4_tolerance']
    for snr in SNRS:
        name=f'p4_k20_s{snr}_r2_l1'
        spec=contract['conditions'][name]
        clean=np.stack([load(s,ACTIVE4,hardware_loads(src['p4_code'][:20],ron=2,loss=1,tolerance=t))[0]
                        for s,t in zip(S,tol)])
        y=clean+noise[:,:20]*spec['thermal_sigma']
        np.testing.assert_allclose(y,src[name+'_raw'],atol=1e-13,rtol=1e-13)
        checks[name]=float(abs(y-src[name+'_raw']).max())
        checks[name+'_model_sigma']=spec['model_sigma']
    assert checks['p4_k20_s70_r2_l1_model_sigma']==checks['p4_k20_s80_r2_l1_model_sigma']
    codes=candidate_codes(hidden['h2_code'])
    assert len(np.unique(codes,axis=0))==N
    gamma=hardware_loads(codes,ron=2,loss=1)
    np.testing.assert_array_equal(ACTIVE4,src['p4_active'])
    write_npz(out/'public.npz',**{k:src[k] for k in ('objects','axes','z_empty_coarse','z_empty_fine')},
              codes=codes,gamma=gamma,floor=spec['model_sigma'])
    write_npz(out/'instrument.npz', S=S,tol=tol,noise=noise[:,:24])
    write_npz(out/'oracle_only.npz',truth=hidden['truth'])
    write_npz(out/'prediction_geometry.npz',
              **{k:hidden[k] for k in ('z_h1_empty','z_h2_empty','h1_obs_indices','h2_active','h2_gamma','h2_code')})
    write_npz(out/'scoring.npz',**{k:hidden[k] for k in ('truth','truth_fine','names','fine_axes',
              'h1_clean','h1_raw','h1_empty','h2_clean','h2_raw','h2_empty')})
    write_json(out/'config.json',{k:contract[k] for k in ('geometry','geometry_config','discretization',
                                                        'coarse_n','fine_n','observations')})
    write_json(out/'replay_check.json',checks)
    print(checks)

if __name__ == '__main__':
    prepare(WORK if len(sys.argv)==1 else Path(sys.argv[1]))
