"""Build one incremental numerical archive from the sealed lists. Requires no cloud configuration."""
from pathlib import Path
import csv,json,time,zipfile
R=Path(__file__).resolve().parent
U=R.parent
ROOT=U.parents[1]
J=ROOT/'.artifacts'/U.name
A=J/R.name
E=R/'evidence'
def read(path):return json.loads(path.read_text())
def list_files():
    lock=read(E/'seal.json')
    assert lock['complete'] and lock['jobs']==lock['forecasts']==125
    files=set()
    for name in lock['files']:
        p=A/name
        assert p.relative_to(A).parts[0]=='results' and p.suffix=='.npz'
        files.update([p,p.with_suffix('.json')])
    for i in range(15):
        for b in (0,1,2):
            p=A/'dev'/f'val{i:02}_b{b}.npz'
            files.update([p,p.with_suffix('.json')])
    for i in range(200):
        p=A/'fit'/f'fit{i:03}.npz'
        files.update([p,p.with_suffix('.json')])
    for i in range(10):
        p=A/'hardware'/f'fit{i:03}.npz'
        files.update([p,p.with_suffix('.json')])
    assert len(files)==760
    for label in ('leftfit','rightfit','fitnet','develop','mainpanel','parent','contrast','pressure','gl','hardware'):
        files.add(A/'logs'/(label+'.log'))
    for key in ('loss.csv','training.json','blind.pt','full.pt'):files.add(A/'learn'/key)
    parent=read(E/'parent_seal.json')
    assert parent['complete'] and parent['jobs']==len(parent['files'])==12
    for name in parent['files']:
        p=A/'parent_gpu'/name
        base=p.parents[1]
        assert base.parent==A/'parent_gpu' and p.parent.name=='predictions'
        files.update([p,base/'dispatch.json',base/'execution.json',base/'trajectories'/p.name,
                      base/'polish_trace'/(p.stem+'.json')])
        for key in ('extension','extension_round2'):
            report=base/key/(p.stem+'.json')
            files.add(report)
            row=read(report)
            if row['did_extend']:
                files.add(base/('before_'+key)/p.name)
                if row['accepted']:files.add(base/(key+'_trajectories')/p.name)
    for folder,n in [('contrast_panel',20),('cavity_trajectory',82),('fresnel_trajectory',228)]:
        rec=[p for p in (U/folder/'manifest.txt').read_text().splitlines() if p.strip()]
        assert rec and len(set(rec))==len(rec)
        if n:assert len(rec)==n
        for name in rec:
            path=J/folder/name
            assert path.is_relative_to(J/folder)
            if folder=='fresnel_trajectory':
                assert path.suffix in ('.npz','.json','.csv','.log','.txt','.py','.md','.npy')
                assert not ('raw' in path.name or 'measurement' in path.name)
            files.add(path)
    return sorted(files)
def main():
    paths=list_files()
    outfile=A/'pm-p5-v2-trajectory-20261213-replay.zip'
    temp=outfile.with_suffix('.part')
    manifest=[]
    start,core=time.perf_counter(),time.process_time()
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in paths:
            key=p.relative_to(ROOT)
            assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(J.resolve())
            assert not set(key.parts)&{'..','control','cloud','inputs','private','raw'}
            assert not any(t in str(key).lower() for t in ('private','oauth','credential','keychain','token','secret'))
            assert p.suffix in ('.py','.txt','.json','.csv','.log','.md','.npz','.npy','.pt'),p
            z.write(p,key.as_posix(),compress_type=(zipfile.ZIP_STORED if p.suffix in ('.npz','.pt') else zipfile.ZIP_DEFLATED))
            manifest.append((key.as_posix(),p.stat().st_size))
            nap=(time.process_time()-core)/.28-(time.perf_counter()-start)
            if nap>.04:time.sleep(nap)
    temp.replace(outfile)
    with (E/'package.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['path','bytes'])
        w.writerows(manifest)
    print(len(paths),'items',outfile,outfile.stat().st_size)
if __name__=='__main__':main()
