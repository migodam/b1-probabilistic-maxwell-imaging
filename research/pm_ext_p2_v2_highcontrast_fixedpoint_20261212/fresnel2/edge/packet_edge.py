"""Pack only the prior approved fit view and exact sources for the edge hypothesis."""
from pathlib import Path
import json,sys,zipfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from packet2 import collect,sha,CACHE as PARENT
CACHE=PARENT/'edge'
EVID=HERE/'evidence'
def select():
    rows=collect('pilot')
    chosen={k:p for k,p in rows.items() if k.startswith('data/') or k in (
        'campaign.py','inverse.py','physical.py','bench_dyadic.py','fresnel_dbim.py','cie3d.py',
        'batched_vie.py','kernel3.py','probe.py','prior2.py')}
    files={**chosen,**{key:HERE/key for key in ('anchor.py','edge.py','FREEZE_ZH.md')}}
    assert len([k for k in files if k.startswith('data/')])==5
    return files
def pack():
    from anchor import verify
    EVID.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True,parents=True)
    (EVID/'math.json').write_text(json.dumps(verify(),indent=1)+'\n')
    files=select()
    info={k:sha(v) for k,v in files.items()}
    for k,p in files.items():
        if k.endswith('.py'):compile(p.read_text(),k,'exec')
    manifest=EVID/'provenance.json'
    if manifest.exists():assert json.loads(manifest.read_text())==info
    manifest.write_text(json.dumps(info,sort_keys=True,indent=1)+'\n')
    path=CACHE/'edge.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for k,p in files.items():z.write(p,k)
        z.write(manifest,'edge.json')
    print(path.name,path.stat().st_size,sha(path))
if __name__=='__main__':pack()

