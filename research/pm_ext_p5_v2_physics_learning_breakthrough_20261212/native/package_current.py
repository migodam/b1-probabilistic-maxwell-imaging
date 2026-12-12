"""Only new, explicitly named numerical evidence. No cloud profiles or raw measured TP."""
from pathlib import Path
import csv,json,zipfile,time
X=Path(__file__).resolve().parent
U=X.parent
ROOT=U.parents[1]
J=ROOT/'.artifacts'/U.name
Y=J/X.name
def main():
    paths=set()
    seal=json.loads((X/'evidence/seal.json').read_text())
    assert seal['complete'] and seal['jobs']==101 and seal['forecasts']==411
    for key in seal['files']:
        p=Y/key
        paths.update((p,p.with_suffix('.json')))
    for i in (1,3,5,7,9,0,2):
        for k in ('2','10','50','1_repair','10_repair'):
            for ext in ('.npz','.json'):
                paths.add(Y/'dev'/f'val{i:02}_k{k}{ext}')
    assert len(paths)==272
    for lab in ('devone','devtwo','oldvolume','oldblind','freshvolume','stressover'):
        paths.add(Y/'logs'/(lab+'.log'))
    for lab in ('figure','limits','run'):paths.add(J/'phase_prior'/(lab+'.log'))
    specs=[a.strip() for a in (U/'offset_panel/manifest.txt').read_text().splitlines() if a.strip()]
    assert len(specs)==20
    paths.update(J/'offset_panel'/s for s in specs)
    with (U/'cavity_response/PACKAGE_FILES.csv').open() as f:
        for r in csv.DictReader(f):
            if r['role']=='evidence':
                p=ROOT/r['path']
                assert p.is_relative_to(J/'cavity_response')
                paths.add(p)
    assert len(paths)==358
    target=Y/'pm-p5-v2-overlapping-20261212-replay.zip'
    tmp=target.with_suffix('.part')
    t,c=time.perf_counter(),time.process_time()
    listing=[]
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in sorted(paths):
            key=p.relative_to(ROOT)
            assert not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(J.resolve())
            assert not {'private','control','cloud','raw','online','inputs','..'}&set(key.parts)
            assert 'private' not in str(p) and p.suffix in ('.npz','.json','.csv','.log','.txt','.md','.py')
            z.write(p,key.as_posix(),compress_type=zipfile.ZIP_STORED if p.suffix=='.npz' else zipfile.ZIP_DEFLATED)
            listing.append((key.as_posix(),p.stat().st_size))
            nap=(time.process_time()-c)/.28-(time.perf_counter()-t)
            if nap>.04:time.sleep(nap)
    tmp.replace(target)
    with (X/'evidence/package.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['path','bytes']);w.writerows(listing)
    print(len(paths),target,target.stat().st_size)
if __name__=='__main__':main()
