"""Build separate inference-only release assets. No GT or held-out waves, including derived scores."""
from pathlib import Path
import io, json, zipfile
import numpy as np
HERE=Path(__file__).resolve().parent
P=HERE.parent
R=P.parents[1]
H=P.parent/'port_maxwell_highres_3d_benchmark_20261211'
G=P.parent/'port_maxwell_gpu_fresnel_20261207/refine'
B=P.parent/'port_maxwell_parasitic_ceiling_break_20261209'
D=R/'.artifacts'/P.name
legal=R/'.artifacts'/H.name/'legal'
NAMES=('four_cubes','eccentric_core_shell','hollow_cube','two_cubes','crossed_bars','graded_shell')
def blob(arrays):
    packet=io.BytesIO()
    np.savez_compressed(packet,**arrays)
    return packet.getvalue()
def build(mode):
    a=D/f'pm-p5-online-{mode}.zip'
    sources=[G/'kernel3.py',H/'physics.py',H/'contract.py',B/'design.py',B/'network.py']
    if mode=='cpu':
        sources.extend([P/v for v in ['common.py','infer.py','rf.py','stability.py','accelerator/canonical.py','evidence/weights.npz','evidence/training.json']])
        sources.extend([H/'material_polish.py',H/'reconstruct.py',legal/'design.npz'])
    else:
        assert mode in ('cuda','cuda80')
        sources.extend([H/'mps_physics.py',HERE/'fine.py'])
    with zipfile.ZipFile(a,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sources:z.write(p,p.relative_to(R))
        if mode=='cpu':
            for name in NAMES:
                p=legal/(name+'.npz')
                with np.load(p) as src:
                    z.writestr(str(p.relative_to(R)),blob({key:src[key] for key in
                        ('coded_70','coded_80','coded_sigma_70','coded_sigma_80')}))
        else:
            with np.load(legal/'design.npz') as d:data={'gamma':d['gamma']}
            snr=80 if mode=='cuda80' else 70
            for name in NAMES:
                for arm in ['C','A','B']:
                    key=f'{name}_{snr}_{arm}'
                    path=D/'predictions'/(key+'.npz')
                    meta=json.loads(path.with_suffix('.json').read_text())['records'][0]
                    assert meta['budget']=='six' and meta['steps']==6 and meta['max_prediction_state']<=1e-5
                    with np.load(path) as src:data[key]=src['six_x']
            z.writestr(str((HERE/'fine_input.npz').relative_to(R)),blob(data))
    print(a,a.stat().st_size)

def notebook():
    modes='''# @title 选择独立的云端任务
mode = "cuda" # @param ["cuda", "cuda80", "cpu", "closure"]
workers = 2 # @param {type:"integer"}
assert mode in ("cpu","cuda","cuda80","closure") and 1<=workers<=4
import io, os, sys, tempfile, urllib.request, zipfile, shutil, subprocess, json
from pathlib import Path
if mode.startswith("cuda"):
    import torch
    assert torch.cuda.is_available() and any(k in torch.cuda.get_device_name() for k in ["T4","L4"]), "请选择 T4 或 L4"
asset="cpu" if mode=="closure" else mode
url="https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/pm-p5-physics-learning-20261212/pm-p5-online-"+asset+".zip"
run=Path(tempfile.mkdtemp(prefix="pm-p5-"))
with urllib.request.urlopen(url,timeout=120) as response, zipfile.ZipFile(io.BytesIO(response.read())) as z:
    for path in z.namelist():
        assert (run/path).resolve().is_relative_to(run)
        assert "vault" not in path and not path.endswith(".exp")
        print(path)
    z.extractall(run)
p=run/"research/pm_ext_p5_physics_learning_20261212"
d=run/".artifacts"/p.name
print("临时目录", run)
'''
    script='''# @title 计算并封存（复跑本格会复用该临时目录内已完成的 CPU 预测）
import numpy,scipy
print(sys.version,numpy.__version__,scipy.__version__)
if mode.startswith("cuda"):
    subprocess.run([sys.executable,"-u",str(p/"accelerator/fine.py")],cwd=run,check=True)
    export=p/"accelerator/fine_sealed.npz"
    if mode=="cuda80":export=export.rename(export.with_name("fine80_sealed.npz"))
elif mode=="closure":
    subprocess.run([sys.executable,"-u",str(p/"accelerator/canonical.py")],cwd=run,check=True)
    export=p/"canonical_sealed.npz"
else:
    subprocess.run([sys.executable,"-u",str(p/"infer.py"),"--workers",str(workers)],cwd=run,check=True)
    seal=json.loads((p/"evidence/prediction_seal.json").read_text())
    assert seal["complete"] and seal["endpoints"]==120
    export=run/"cpu_predictions.zip"
    with zipfile.ZipFile(export,"w",zipfile.ZIP_DEFLATED) as z:
        for x in list((d/"predictions").glob("*.npz"))+list((d/"predictions").glob("*.json"))+[p/"evidence/prediction_seal.json",p/"evidence/inference_clock.json"]:
            z.write(x,x.relative_to(run))
print("封存完成",export,export.stat().st_size)
'''
    header='''# Port–Maxwell P5｜分离的云端复算
**一次选一个任务。** 用 CPU 重放 84 条 12³ 反演和 36 个精修终点，用 closure 模式在云端 CPU 检查数字输入一致性，或用 T4/L4 把 70 dB（cuda）或 80 dB（cuda80）的各 18 个材料预测在 24³ 上做全波读出。后者为附加诊断。用 GPU 模式只下载无标签材料与公开算子，CPU 模式只下载成像输入、权重与算子。全程不挂载 Drive，不包含实测原件、测试标签或盲测复波。请按需选择运行时，云端会消耗相应算力。运行完下载结果并断开运行时。

[论文与实验](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/pm_ext_p5_physics_learning_20261212/) · [数据合同与本地离线评分](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/pm_ext_p5_physics_learning_20261212/handoff.html)
'''
    def cell(t,source):
        d={'cell_type':t,'metadata':{},'source':source.splitlines(keepends=True)}
        if t=='code':d.update(execution_count=None,outputs=[])
        return d
    doc={'nbformat':4,'nbformat_minor':4,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3'}},
         'cells':[cell('markdown',header),cell('code',modes),cell('code',script),
                  cell('code','from google.colab import files\nfiles.download(str(export))\n')]}
    for x in doc['cells'][1:]:compile(''.join(x['source']),'P5.ipynb','exec')
    (HERE/'P5.ipynb').write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n')
if __name__=='__main__':build('cpu');build('cuda');build('cuda80');notebook()
