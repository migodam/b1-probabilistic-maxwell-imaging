"""Minimal, private T4/L4 input packages with explicit online allow-lists. No auth or score data."""
from ports import *
import argparse,io,zipfile
LEGACY=H.parent/'port_maxwell_parasitic_ceiling_break_20261209'
KERNEL=H.parent/'port_maxwell_gpu_fresnel_20261207'/'refine/kernel3.py'
def blob(src,fields):
    stream=io.BytesIO()
    with np.load(src,allow_pickle=False) as f:
        np.savez_compressed(stream,**{k:f[k] for k in fields})
    return stream.getvalue()
def pack(dest,split,model):
    assert split in ('panel','val','ood')
    target=J/'models'/model/'current.pt'
    keep=[target,H/'contract.py',H/'physics.py',LEGACY/'design.py',LEGACY/'network.py',KERNEL,P/'rf.py']
    keep+=[U/f for f in ['ports.py','gpu.py','krylov.py','lm.py','lift.py','sensitivity.py','prior.py',
                           'inversion.py','experiment.py','cloud.py','cloud_batch.py']]
    if split=='panel':
        lock=json.loads((E/'lock.json').read_text())
        assert lock['model']==model and 'cuda' in lock['backend']
        keep.extend([E/'lock.json',E/'policy.json',target.with_name('clock.json')])
    else:
        keep+=[p for p in (E/'dev2.json',E/'policy.json') if p.is_file()]
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in keep:z.write(p,p.relative_to(ROOT))
        src=SRC/'legal/design.npz'
        z.writestr(str(src.relative_to(ROOT)),blob(src,('frequency_ghz','hold_frequency_ghz','gamma','background_s','n','n_truth')))
        if split=='panel':
            for n in TARGETS:
                src=SRC/'legal'/f'{n}.npz'
                z.writestr(str(src.relative_to(ROOT)),blob(src,('coded_70','coded_sigma_70','coded_80','coded_sigma_80')))
        else:
            for src in sorted((J/'data'/split).glob('*.npz')):
                z.writestr(str(src.relative_to(ROOT)),blob(src,('y','sigma','snr')))
        for k in z.namelist():
            assert not any(v in k for v in ('private','scores.csv','vault','.exp','seal.json','predictions/'))
    print('online package',split,dest.name,dest.stat().st_size,flush=True)
def get_results(dest,split,tag):
    assert split in ('panel','val','ood')
    folder=J/split if split=='panel' else J/split/tag
    cnt=0
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.glob('*.npz')):
            if not f.with_suffix('.json').is_file():continue
            for p in (f,f.with_suffix('.json')):z.write(p,p.relative_to(ROOT))
            cnt+=1
    print('sealed forecasts',split,cnt,dest.stat().st_size,flush=True)
def receive(dest,split,tag):
    import re
    folder=J/split if split=='panel' else J/split/tag
    with zipfile.ZipFile(dest) as z:
        for info in z.infolist():
            p=(ROOT/info.filename).resolve()
            assert p.parent==folder.resolve() and re.fullmatch(r'[a-z_0-9]+_(70|80)_(A|INIT|C|CAL|RAW)\.(npz|json)',p.name)
            if p.exists():continue
            z.extract(info,ROOT)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['pack','get','receive'])
    a.add_argument('destination',type=Path)
    a.add_argument('--split',required=True,choices=('val','ood','panel'))
    a.add_argument('--model',default='final200')
    a.add_argument('--tag',default='dev2')
    args=a.parse_args()
    if args.action=='pack':pack(args.destination,args.split,args.model)
    else:(receive if args.action=='receive' else get_results)(args.destination,args.split,args.tag)
