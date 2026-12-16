"""Study-local replay using a specified set of archive dependencies and an empty destination."""
import csv,os,sys,shutil,zipfile,tempfile,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent; R=P.parents[1];W=R/'.artifacts'/P.name
A='research/paper_a_vpd_p0p1_validation_20261216/'
def inputs():
    paths=set()
    for name in ('input_manifest','added_inputs','B_inputs','C1_inputs'):
        for row in csv.DictReader(open(P/'data'/(name+'.csv'))):
            f=row['file']
            if name in ('B_inputs','C1_inputs'):paths.add(f)
            if f.startswith(A):
                k=f[len(A):]
                if k.startswith(('data/train/','data/offline/','data/fit/','data/replay/','tables/Y_')) or k in (
                     'source/contract.py','source/dyad.py','source/fast.py','source/field.py','source/fit.py',
                     'source/objects3.py','source/optimizer.py','source/tg_current.py','source/vpd_evidence/compare.py',
                     'cases.py','design.py','score.py','observations.csv'):paths.add(f)
            if '/paper_c_interventions_20261215/em3d/' in f and ('/legal/' in f or '/truth/' in f or Path(f).name in ('estimate_em.py','common_em.py','reference.csv')):paths.add(f)
    for f in sorted(paths):
        assert f.startswith(('research/','.artifacts/')) and '..' not in Path(f).parts
        yield R/f
def arrays():
    for key in ('a/input','a/run','a/same','b','c','c2'):
        for f in sorted((W/key).rglob('*')):
            if f.is_file() and 'mpl' not in f.parts and f.suffix in ('.npz','.json','.csv','.py'):yield f
def study():
    for f in sorted(P.rglob('*')):
        if f.is_file() and f.suffix in ('.sh','.py','.md','.html','.csv','.txt','.log','.png','.json','.svg','.pdf'):yield f
def package():
    a=list(inputs());b=list(arrays())
    with (P/'data/manifest.csv').open('w',newline='') as out:
        w=csv.writer(out,lineterminator='\n');w.writerow(['group','path','bytes'])
        for name,fs in [('archived',a),('experiment',b),('study',study())]:
            for f in fs:
                if f!=P/'data/manifest.csv':w.writerow([name,f.relative_to(R),f.stat().st_size])
    dest=W/'abc-replay.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in [*a,*b,*study()]:
            z.write(f,f.relative_to(R),compress_type=zipfile.ZIP_STORED if f.suffix in ('.npz','.png','.pdf') else zipfile.ZIP_DEFLATED)
    print('Replay archive',dest.name,len(a),'inputs',len(b),'derived files',dest.stat().st_size,'bytes')
def copy(f,dst):
    out=dst/f.relative_to(R);out.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,out)
def replay(mode,folder):
    full=mode=='fresh'
    folder.mkdir(parents=True,exist_ok=False)
    for f in inputs():copy(f,folder)
    for f in study():
        if f.suffix in ('.py','.sh') or (f.parent.name=='data' and (not full or f.name in
                ('observations.csv','added_observations.csv','input_manifest.csv','added_inputs.csv','B_observations.csv','B_inputs.csv','C1_inputs.csv','environment.json'))):
            copy(f,folder)
    dst=folder/P.relative_to(R)
    for s in ('logs','data','figures'):(dst/s).mkdir(exist_ok=True)
    if not full:
        for f in arrays():copy(f,folder)
    def job(*args):
        st=time.perf_counter()
        print('Running',*args,flush=True)
        env=dict(os.environ,MPLCONFIGDIR=str(folder/'.mpl'))
        for k in ('C4_EM_STORE','ABC_WORK','ABC_A','C1_OUTPUT','C1_RUN','PAPERC_TABLES','PAPERC_OUT','PYTHONPATH'):
            env.pop(k,None)
        with (dst/'logs'/('replay_'+args[0]+'.log')).open('w') as stream:
            run=subprocess.run([sys.executable,*args],cwd=dst,env=env,stdout=stream,stderr=subprocess.STDOUT)
        output=(dst/'logs'/('replay_'+args[0]+'.log')).read_text()
        if run.returncode:print(output[-2400:]);run.check_returncode()
        print(output.strip().split('\n')[-1],round(time.perf_counter()-st,2),'s',flush=True)
    if full:
        job('a_paths.py');job('a_cpu.py','fit','pred');job('a_recover.py')
        for band in ('II','III'):job('a_same.py',band)
    job('a_scores.py');job('a_length.py');job('a_curvature.py')
    if full:job('a_precision.py');job('a_boundary.py')
    if full:job('b_run.py')
    else:job('b_verify.py');job('b_plot.py')
    job('c1_run.py','all' if full else 'verify')
    if full:job('c2_noise.py');job('c2_account.py')
    else:job('c2_noise.py','report')
    job('artwork.py');job('a_first.py')
    job('check_results.py',mode)
    if not full:
        import math
        for tab,fields in [('A_endpoints','fine_rel fine_iou H1 H2 joint'),('A_refresh','fine_rel H1 H2 joint'),('A_same_point','cos_step native_L2_after'),
                           ('C_common','shared old_over1 new_over1'),('C2_rates','hits median_pct U_med_pct')]:
            load=lambda p:list(csv.DictReader(open(p/'data'/(tab+'.csv'))))
            old,new=load(P),load(dst)
            assert len(old)==len(new)>0
            for i,(r,s) in enumerate(zip(old,new)):
                for k in fields.split():assert math.isclose(float(r[k]),float(s[k]),rel_tol=1e-8,abs_tol=1e-9),(tab,i,k)
        print('Archived endpoint scores and new paired results agree.')
    print('Completed',mode,flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='package':package()
    elif mode=='verify' and len(sys.argv)==2:
        with tempfile.TemporaryDirectory(prefix='abc_',dir=W) as base:replay(mode,Path(base)/'replay')
    elif mode in ('verify','fresh') and len(sys.argv)==3:
        dest=Path(sys.argv[2]).resolve()
        print('Recomputed files in',dest)
        replay(mode,dest)
    else:raise SystemExit('run.sh verify [new-directory] | fresh new-directory')
