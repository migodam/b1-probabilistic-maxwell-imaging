"""Extra full-wave predictions from the two baseline spectra only, using nominal switches."""
import json,os,argparse
from time import perf_counter,process_time
import numpy as np
from b_model import CASES,RUN,contract,reserve_gpu
from b_fit import fixtures,predict
from score_b import lift
from score_extra import project
OUT=RUN/'projection'
BASELINES=('const','ind')
FAMILIES=('fixed','two','cone')
CASES_TO_RUN=[(c,m,k) for c in CASES for m in BASELINES for k in FAMILIES]

def projected(c,m,k):
    with np.load(RUN/'predictions'/f'{c}_{m}.npz') as z:train=z['eps'][:6].copy()
    if k=='cone':theta,eps,_=project(train,True)
    else:theta,eps=lift(train,k,True)
    assert np.min(eps.imag)>=-1.e-10 and np.min(eps.real)>=1.-1.e-10 and np.all(np.isfinite(eps))
    return theta,eps

def check():
    inventory=[]
    for c,m,k in CASES_TO_RUN:
        name=f'{c}_{m}_{k}.npz'
        theta,eps=projected(c,m,k)
        with np.load(OUT/name) as z:
            for key,ref in [('theta',theta),('eps',eps)]:np.testing.assert_allclose(z[key],ref,atol=1.e-8)
            a=json.loads(z['audit'].item())
            assert len(a)==7
            for item in a:
                chk=item['audit']
                assert chk['max_original_residual']<3.e-6
                assert chk['main_min_hermitian_z']>=-1.e-6 and chk['main_spectral_norm_s']<1.+1.e-6
            for g,shape in [('coded',(6,24,4,4)),('h1',(6,24,2,4)),('h2',(24,4,4)),('h12',(24,2,4))]:
                assert z[g].shape==shape and np.all(np.isfinite(z[g]))
        inventory.append(name)
    manifest=OUT/'sealed.json'
    if not manifest.exists():contract.write_json(manifest,dict(complete=True,files=inventory))
    assert json.loads(manifest.read_text())['files']==inventory
    print(len(inventory),'complete projection endpoints')

def main(device):
    assert json.loads((RUN/'sealed.json').read_text())['complete']
    OUT.mkdir(exist_ok=True)
    if (OUT/'sealed.json').exists():check();return
    wait=perf_counter()
    if device=='mps':reserve_gpu()
    tw,tc=perf_counter(),process_time()
    with np.load(RUN/'legal'/'design.npz') as a:gamma=a['gamma']
    probes=fixtures(device,True)
    summary=dict(device=device,wait_s=tw-wait,setup_s=perf_counter()-tw,setup_cpu_s=process_time()-tc)
    count=0
    try:
        for c,m,k in CASES_TO_RUN:
            f=OUT/f'{c}_{m}_{k}.npz'
            if f.exists():continue
            t,cpu=perf_counter(),process_time()
            theta,eps=projected(c,m,k)
            elapsed=perf_counter()-t
            q,a=predict(eps,gamma,False,probes)
            contract.write_npz(f,theta=theta,eps=eps,**q,audit=json.dumps(a),device=device,
                wall_s=perf_counter()-t,cpu_s=process_time()-cpu,projection_wall_s=elapsed)
            print(c,m,k,round(perf_counter()-t,3),flush=True)
            count+=1
        check()
    finally:
        with (OUT/'runs.jsonl').open('a') as out:
            out.write(json.dumps(dict(**summary,finished=count,wall_s=perf_counter()-tw,cpu_s=process_time()-tc))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=('mps','cpu'),default='mps')
    p.add_argument('--check-only',action='store_true')
    opt=p.parse_args()
    if opt.check_only:check()
    else:main(opt.device)
