"""Offline acquisition only. No access to held-out probes or 3.36 GHz measurements."""
from common import *
def freq_packet(f,seed,truth,tol,active,codes):
    t=wall();c=cpu()
    fine=model(f,True);coarse=model(f)
    zfine=fine.forward(np.zeros(fine.shape))[0]
    zcoarse=coarse.forward(np.zeros(coarse.shape))[0]
    Sref=z_to_s(fine.forward(design.material(fine,-1))[0])[0]
    Sc=z_to_s(coarse.forward(design.material(coarse,-1))[0]+zfine-zcoarse)[0]
    boards,nom,live=hardware(f)
    g=loads(codes,f)
    nominal=bridge._absolute_plane(boards[0],nom)
    w=[nominal.predict(load(S,active,g)[0])[0] for S in (Sref,Sc)]
    sigma=bridge.rms(upper(w[0]-w[1]))/np.sqrt(2)
    waves=[];defects=[]
    for x in truth:
        z=fine.forward(x,audit=True)[0]
        defects.append(float(fine.last_audit['relative_state_residual']))
        waves.append(z_to_s(z)[0])
    assert max(defects)<1e-8
    gt=np.stack([loads(codes,f,t) for t in tol])
    original=bridge._hardware
    bridge._hardware=lambda *args:(boards,nom,live)
    try:
        p,hidden,meta=bridge.capture(z_to_s(zfine)[0],np.stack(waves),active,codes,gt,
             snr=75,ron=2.,loss=1.,model_sigma=sigma,frequency=f,seed=seed)
    finally:
        bridge._hardware=original
    p['calibration_sigma_real']/=4.
    p['empty_standard_raw']=hidden['empty_standard_clean']+hidden['standard_thermal_direction']*p['calibration_sigma_real']
    p.update(z_empty_fine=zfine,z_empty_coarse=zcoarse)
    return p,gt,hidden['target_clean'],dict(freq_ghz=f*3,seed=seed,max_state=max(defects),
         model_sigma=sigma,target_sigma=p['target_sigma_real'],blank_sigma=p['calibration_sigma_real'],
         elapsed=wall()-t,process_cpu=cpu()-c,gamma_max=np.max(abs(gt)))
def run():
    t=wall();c=cpu()
    contract=configuration()
    with np.load(HD/'sealed.npz',allow_pickle=False) as store:
        truth=store['truth_fine'];tol=store['p4_tolerance']
    with np.load(ED/'canonical_instrument/bridge_sealed.npz',allow_pickle=False) as store:
        gt0=store['gamma_true'];clean=store['target_clean']
    first=read(ED/'fit_packets/switch_error_16.npz')
    exact=read(ED/'fit_packets/paired_16.npz')
    a,code=first['active'],first['codes']
    assert len(truth)==6 and tol.shape==(6,8,3,3)
    np.testing.assert_allclose(gt0,np.stack([loads(code,1.,x) for x in tol]),rtol=1e-14,atol=1e-14)
    np.testing.assert_array_equal(exact['gamma_characterized'],gt0)
    for key in first:
        if key!='gamma_characterized':np.testing.assert_array_equal(first[key],exact[key])
    packets=[first];truth_g=[gt0];clean_raw=[clean];cost=[]
    for k,f in enumerate(FREQ[1:],1):
        p,g,w,r=freq_packet(float(f),2612129200+k,truth,tol,a,code)
        cost.append(r);packets.append(p);truth_g.append(g);clean_raw.append(w)
        print('acquired',r,flush=True)
    truth_g=np.stack(truth_g,axis=1)
    shared=np.random.default_rng(2612129211)
    phase=shared.uniform(-PHI,PHI,(6,8));amp=shared.uniform(-AMP,AMP,(6,8,3))
    order=np.random.default_rng(2612129212).permutation(18)
    mapping=[]
    template=('target_raw','empty_standard_raw','p_loads_declared','p_empty_anchor',
        'off_board_y','target_sigma_real','calibration_sigma_real','model_sigma_real',
        'z_empty_coarse','z_empty_fine')
    for i in range(6):
        for si,scene in enumerate(SCENES):
            token=int(order[3*i+si])
            gt=truth_g[i]
            if scene=='legacy':
                declared=np.stack([p['gamma_characterized'][i] for p in packets])
            elif scene=='shared':
                drift=np.exp(1j*FREQ[:,None,None]*phase[i,None,None,:])
                declared=gt*drift*(1+amp[i].ravel()[lookup(code)][None,:,:])
            else:
                declared=gt
            assert np.max(abs(declared))<1
            arrays={key:np.stack([p[key][i] if key in ('target_raw','empty_standard_raw') else p[key] for p in packets]) for key in template}
            arrays.update(gamma=declared,active=a,codes=code,freq=FREQ)
            dump(OUT/'legal'/f'{token:02d}.npz',**arrays)
            mapping.append(dict(token=token,i=i,scene=scene,parent_observation_id=contract['observation_ids'][i],
              object_id=str(first['objects'][i]),observation_id=contract['observation_ids'][i]+'__b2_'+scene))
    dump(OUT/'vault'/'ancillary.npz',gamma=truth_g,delay_phase=phase,amplitude=amp,target_clean=np.stack(clean_raw,axis=1))
    write_json(OUT/'vault'/'mapping.json',mapping)
    write_json(OUT/'vault'/'acquisition.json',dict(cost=cost,wall=wall()-t,cpu=cpu()-c))
    print('acquisition block complete',len(mapping),wall()-t)
if __name__=='__main__':run()
