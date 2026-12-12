"""Self-contained open-domain archive and isolated replay trees. Never modify raw packets."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import argparse,shutil
U=Path(__file__).resolve().parent
ROOT=U.parents[1]
R=ROOT/'research'
A=ROOT/'.artifacts'
W=A/U.name
B='port_maxwell_highres_3d_benchmark_20261211'
P='pm_ext_p7_adaptive_codebook_20261212'
ARCHIVE='pm-p7-v2-realtime-replay.zip'
PRIVATE={'ORIGINAL_REQUEST.md','TASK_RESUME.md','.DS_Store'}
def tree(folder,suffixes):
    for p in sorted(folder.rglob('*')):
        if not p.is_file() or p.suffix not in suffixes or p.name in PRIVATE:continue
        if '__pycache__' in p.parts or p.name.endswith('.tmp.npz'):continue
        yield p
def source():
    files={B:'acquire.py physics.py contract.py reconstruct.py score.py FREEZE_ZH.md evidence/highres_3d_scores.csv',
          P:'oed.py evaluate_open.py settings.py solve.py accelerate.py final_fit.py instrument.py io_utils.py simd.py green12.cpp',
          'port_maxwell_parasitic_ceiling_break_20261209':'network.py design.py',
          'port_maxwell_gpu_fresnel_20261207':'refine/kernel3.py'}
    for folder,names in files.items():
        for n in names.split():yield R/folder/n
    yield from tree(U,{'.py','.cpp','.css','.txt','.sh','.md','.json','.csv','.npz','.png','.pdf','.html'})
def parents():
    for d in ('legal','vault'):yield from tree(A/B/d,{'.npz','.json'})
    for n in sorted((A/B/'vault').glob('*.npz')):
        for snr in (70,80):
            for method in ('pm_one_stage','vvna_passive_cov','vvna_free_unweighted'):
                yield A/B/'predictions'/f'{n.stem}_{snr}_{method}.npz'
            for k in (12,16,24):
                for b in ('empty','random','archive') if k==24 else ('empty','random'):
                    yield A/P/'legal'/f'{n.stem}_{snr}_{b}_k{k}_t{2*k}.npz'
def members(mode):
    yield from source()
    if mode=='code':return
    yield from parents()
    if mode=='fresh':return
    exts={'.json','.npz'}
    yield from tree(W/'sparse_open',exts)
    for file in ('cache.npz','network.npz','acquisition.json','static.json','uniform.json','wiring/design.json','wiring/acquisition.json'):
        yield W/file
    for folder in (W,W/'native',W/'wiring'):
        yield from tree(folder/'legal',{'.npz'})
    if mode=='fit':return
    for folder in (W,W/'native',W/'wiring'):
        for sub in ('audit','pred','before','pre_refine','precision','extensions'):
            yield from tree(folder/sub,exts)
        yield folder/'seal.json'
    yield W/'uniform_seal.json'
    yield from tree(W/'postfit',exts)
    yield from tree(W/'duplicates',{'.npz'})
    for sub in ('solverdev/tests.json','x_check.log','x_check_rejected.log','remote/pred/four_cubes_s70_k24_empty.npz',
                'remote/audit/four_cubes_s70_k24_empty.npz'):
        p=W/sub
        if p.is_file() and (p.suffix!='.log' or 'Traceback' not in p.read_text(errors='ignore')):yield p
def stage(mode,out):
    d=out.resolve()
    if d.exists() and any(d.iterdir()):raise SystemExit('Output folder must be empty')
    if d.is_relative_to(U):raise SystemExit('Choose a folder outside the public source tree')
    for f in members(mode):
        p=d/f.relative_to(ROOT)
        p.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(f,p)
    (d/W.relative_to(ROOT)).mkdir(exist_ok=True,parents=True)
def build():
    fn=W/ARCHIVE
    with ZipFile(fn,'w',compression=ZIP_DEFLATED,compresslevel=4) as z:
        for p in members('replay'):
            compress=ZIP_STORED if p.suffix in ('.png','.pdf','.npz') and p.name!='cache.npz' else ZIP_DEFLATED
            z.write(p,p.relative_to(ROOT).as_posix(),compress_type=compress)
        z.writestr('README_ZH.md',f"""# P7-v2 开域复算

压缩包保留 research 和 .artifacts 的相对位置。解压后先看 [交接与复现](research/{U.name}/HANDOFF_ZH.md) 或打开 research/{U.name}/index.html。

```sh
V=research/{U.name}
python3 -m pip install -r "$V/requirements.txt"
sh "$V/reproduce.sh" replay rebuilt
```

replay 在独立的 rebuilt 目录重新计费核对、重算材料、留出预测误差和配对表。若需联合重建三维交互页，请把高 Q 附件另解压到 pec 目录并先执行 `export P7V2_PEC="$PWD/pec/evidence"`。高 Q 从头重放的独立指令在该附件中。
""")
    print(fn.name,fn.stat().st_size)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',type=Path)
    parser.add_argument('--mode',choices=('replay','fit','fresh','code'),default='replay')
    args=parser.parse_args()
    if args.stage:stage(args.mode,args.stage)
    else:build()
