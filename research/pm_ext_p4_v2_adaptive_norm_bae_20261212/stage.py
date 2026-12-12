"""Make isolated 3-D training payloads. The vault is never accessed here."""
from pathlib import Path
import sys,tarfile,os,io,json,argparse
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];OUT=ROOT/'.artifacts'/HERE.name
V1=HERE.parent/'pm_ext_p4_noise_norm_bae_20261212'
HIGH=HERE.parent/'port_maxwell_highres_3d_benchmark_20261211'
H=ROOT/'.artifacts'/HIGH.name
T=ROOT/'.artifacts'/V1.name
sys.path.insert(0,str(HIGH))
from contract import TARGETS,write_npz,write_json
METHOD={'ideal':'ideal_full_array','coded':'pm_one_stage'}
def data(n):return H if n==12 else H/'mps_16x32'
def keys(n):return [f'n{n}_{i}_{v}' for i in range(6) for v in METHOD]
def prepare(n):
    loc=OUT/'legal'
    with np.load(data(n)/'legal/design.npz') as z:
        write_npz(loc/f'design{n}.npz',**{k:z[k] for k in ('gamma','background_s','codes','frequency_ghz')})
    for i,t in enumerate(TARGETS):
        for v,m in METHOD.items():
            with np.load(data(n)/'legal'/f'{t}.npz') as p:
                y=p[v+'_70'];sig=p[v+'_sigma_70']
            with np.load(data(n)/'predictions'/f'{t}_70_{m}.npz') as p:
                x=p['x'][-1];wall=p['seconds'][-1]
            d={}
            for tag in ('BAE','scalar'):
                with np.load(T/'a'/f'n{n}_{t}_{v}_{tag}.npz') as p:
                    d[tag]=p['x'];d[tag+'_wall']=p['seconds']
            write_npz(loc/f'n{n}_{i}_{v}.npz',x=x,y=y,sigma=sig,pilot_wall=wall,**d)
def codes():
    c=OUT/'codes'
    assert (c/'sealed.json').exists()
    for i in range(36):
        with np.load(c/'legal'/f'{i:03d}.npz') as z,np.load(c/'pred'/f'{i:03d}.npz') as p:
            write_npz(OUT/'legal'/f'c{i:03d}.npz',y=z['y'],sigma=z['sigma'],gamma=p['gamma'],weights=p['weights'])
def pack(out,kind):
    def add(p):
        tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
    def subset(p,keys):
        tmp=io.BytesIO()
        with np.load(p) as a:np.savez(tmp,**{key:a[key] for key in keys})
        info=tarfile.TarInfo(p.relative_to(ROOT).as_posix());info.size=tmp.tell()
        tmp.seek(0);tar.addfile(info,tmp)
    with tarfile.open(out,'w:gz') as tar:
        for path in ('em.py','a1.py','optimize.py','image_run.py','transfer.py','develop.py','spectrum.py','extra.py','refine.py','budget.py','new_codes.py','fresh.py','reference.py','integrate.py','engine.py','cli_trial.py','single.py','cpu_jobs.py','nulls.py'):
            if (HERE/path).is_file():add(HERE/path)
        for name in ('physics.py','contract.py'):add(HIGH/name)
        for name in ('network.py','design.py'):add(HERE.parent/'port_maxwell_parasitic_ceiling_break_20261209'/name)
        add(HERE.parent/'port_maxwell_gpu_fresnel_20261207/refine/kernel3.py')
        for name in ('a_metric.py','a_prior.py'):add(V1/name)
        if kind in ('source','audit'):
            add(HIGH/'stages.py')
            for name in ('common','invert'):add(V1/'c_codes'/(name+'.py'))
            for name in ('paths','detect','pilot'):add(HERE/'codes'/(name+'.py'))
            return
        if kind=='paths':
            for n in (12,16):
                for k in keys(n):subset(OUT/'spectra'/(k+'.npz'),['parts'])
            return
        if kind=='codes':
            codes()
            add(OUT/'legal/design12.npz')
            for i in range(36):add(OUT/'legal'/f'c{i:03d}.npz')
        if kind in ('a','dev'):
            for n in (12,16):
                if kind=='a':prepare(n)
                add(T/'moments'/f'n{n}.npz')
                subset(data(n)/'legal/design.npz',['n','gamma','background_s','codes','frequency_ghz'])
                if kind=='a':
                    add(OUT/'legal'/f'design{n}.npz')
                    for k in keys(n):add(OUT/'legal'/f'{k}.npz')
                if kind=='dev':
                    for l in range(4):add(T/'prior'/f'grid{n}_band{l}.npz')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('kind',choices=('source','codes','a','dev','paths','audit'))
    p=a.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    out=OUT/(p.kind+'.tar.gz')
    pack(out,p.kind)
    print(out,out.stat().st_size)

