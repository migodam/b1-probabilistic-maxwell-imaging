"""Create the allow-listed replay archive locally or execute it on a dedicated GPU host.

Run as "python replay.py pack" at the source. On the GPU host execute the extracted
copy of this script with "python replay.py run". No hosted-score data is needed.
"""
import argparse,hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
def file_digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack():
    from packet import make,CACHE
    content={}
    for kind in ('inputs','code','addon'):
        make(kind)
        with zipfile.ZipFile(CACHE/f'{kind}.zip') as z:
            for k in z.namelist():
                assert k not in content
                content[k]=z.read(k)
    for f in ('replay.py','endpoints.py','raw_control.py','recycle_control.py','trajectory.py','evidence/development_versions.json'):
        content[f]= (HERE/f).read_bytes()
    pack=CACHE/'private_replay.zip'
    with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED) as z:
        for k,payload in content.items():z.writestr(k,payload)
    print('For the authorized GPU only',file_digest(pack),pack)
def run_command(command,log,cwd):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    print('run',log,flush=True)
    with (HERE/log).open('a') as stream:
        subprocess.run([sys.executable,'-u',*command],cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
def pilot(tag,plan,execute=True):
    tmp=HERE/'pilot-source'/tag
    for fn,patch in plan.items():
        base=(HERE/fn).read_text().splitlines(True)
        for i,j,txt in reversed(patch['edits']):base[i:j]=txt.splitlines(True)
        out=''.join(base)
        assert hashlib.sha256(out.encode()).hexdigest()==patch['sha256']
        compile(out,fn,'exec')
        if execute:
            tmp.mkdir(parents=True,exist_ok=True)
            (tmp/fn).write_text(out)
    if not execute:return
    for name in ('data','fresnel_dbim.py','cie3d.py','batched_vie.py','kernel3.py','bench_dyadic.py'):
        p=tmp/name
        if not p.exists():p.symlink_to(HERE/name)
    code="""from inverse import *
import pathlib
tag=sys.argv[1]
base=pathlib.Path(sys.argv[2])
jobs={
 'pilotB':[(t,'Port-Cayley',Settings(budget=82,fine=11)) for t in TARGETS]
}
if tag!='pilotB':
 jobs['pilotC']=[(t,'Port-Cayley',Settings(budget=95,fine=15,dev_hold=3,lzero=8e-7,trial_prox=.016)) for t in TARGETS]
 jobs['pilotD']=[(TARGETS[0],'FFT-CIE-I',Settings(budget=50,fine=5))]+[(t,'Port-Cayley',Settings(budget=90,fine=16,dev_hold=3,eta=.55)) for t in TARGETS]
 jobs['pilotE']=[(TARGETS[0],'FFT-CIE-I',Settings(budget=50,fine=6))]
for t,a,opt in jobs[tag]:
 p=base/tag/t
 if tag in ('pilotD','pilotE'):p=p/a
 if (p/'receipt.json').exists():continue
 p.mkdir(parents=True,exist_ok=True)
 r=Run(t,a,opt)
 stop=r.optimize()
 r.finish(p,stop)
 del r
 gc.collect()
 cp.get_default_memory_pool().free_all_blocks()
"""
    run_command(['-c','import sys\n'+code,tag,str(HERE)],tag+'.log',tmp)
    with zipfile.ZipFile(HERE/(tag+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in [HERE/(tag+'.log'),*sorted((HERE/tag).rglob('*'))]:
            if p.is_file():z.write(p,p.relative_to(HERE))
def run():
    for key in ('inputs','code','addon'):
        for path,expected in json.loads((HERE/(key+'.json')).read_text()).items():
            assert file_digest(HERE/path)==expected
    for tag,plan in json.loads((HERE/'evidence/development_versions.json').read_text()).items():
        pilot(tag,plan)
    for name in ('campaign','second','endpoints','raw_control','recycle_control','trajectory'):
        run_command([name+'.py','all'],name+'.log',HERE)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='pack':pack()
    elif mode=='run':run()
    elif mode=='check-pilots':
        for tag,plan in json.loads((HERE/'evidence/development_versions.json').read_text()).items():
            pilot(tag,plan,False)
        print('Historical development code verified')
    else:raise ValueError(mode)

