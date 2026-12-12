"""Make or verify a self-contained public experiment archive. No remote operations."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import hashlib,sys,json,shutil
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RESEARCH=ROOT/'research'
PARENT=RESEARCH/'pm_ext_p7_adaptive_codebook_20261212/cavity'
HIGHQ=RESEARCH/'port_maxwell_highq_parasitic_20261209'
PHYS=RESEARCH/'port_maxwell_parasitic_ceiling_break_20261209'
VEC=RESEARCH/'port_maxwell_vector_20261206'
WORK=ROOT/'.artifacts'/HERE.parent.name/'cavity'
ARCHIVE='p7v2_pec_evidence.zip'
def sources():
    for base,names in (
        (HIGHQ,('config_closed_modal_dual.json','window.py','geometry.py','geometry_scan.py','score_window.py')),
        (PARENT,('core.py','score.py')),
        (PHYS,('acquire.py','design.py','evaluate.py','fit.py','forward.py','inverse.py','network.py')),
        (VEC,('pilot_vec_cavity.py','pilot_yee.py'))):
        for item in names:yield base/item
    for pattern in ('*.py','*.sh','*.md','*.png','*.pdf','requirements.txt','*.csv','*.json','expanded/*.csv','expanded/*.md','expanded/*.json','ensemble/*.csv','ensemble/*.md','ensemble/*.json'):
        yield from sorted(HERE.glob(pattern))
def checked_files(work):
    receipt=json.loads((work/'input_receipt.json').read_text())
    names=set(receipt['files'])
    for prefix in (Path(),Path('expanded'),Path('fast544'),Path('ensemble')):
        root=work/prefix
        c=json.loads((root/'seal.json').read_text())
        names.update(str(prefix/key) for key in c['files'])
        names.update(str(p.relative_to(work)) for p in root.glob('*.json'))
        for case in ('continuation','roundoff'):
            names.update(str(p.relative_to(work)) for p in (root/case).glob('*.npz'))
    names.add('ensemble/dictionary.npz')
    stable=work/'ensemble/stable'
    names.update(str(p.relative_to(work)) for p in stable.glob('*') if p.suffix in ('.npz','.json'))
    for item in sorted(names):yield work/item
def build(work,dest):
    allfiles={str(p.relative_to(ROOT)):p for p in sources()}
    for p in checked_files(work):allfiles['evidence/'+str(p.relative_to(work))]=p
    index={}
    with ZipFile(dest,'w') as z:
        for member,path in sorted(allfiles.items()):
            content=path.read_bytes()
            index[member]=hashlib.sha256(content).hexdigest()
            z.writestr(member,content,compress_type=ZIP_STORED if path.suffix=='.npz' else ZIP_DEFLATED)
        z.writestr('SHA256SUMS',''.join(f'{h}  {name}\n' for name,h in index.items()))
        z.writestr('README_ZH.md',f"""# P7-v2 高 Q PEC 闭腔的独立重放

解压后从本目录运行。建议使用 Python 3.13 独立环境。

```sh
Q=research/{HERE.parent.name}/cavity
python3 -m pip install -r "$Q/requirements.txt"
python3 "$Q/bundle.py" verify .
sh "$Q/reproduce.sh" replay evidence rebuilt
```

原始扫描、预测和证书均在 `evidence`。重放将重新求解细格场，枚举全部 6561 码并独立核对每件最强码，随后重算全部终局的真实预测指标和图表。历史决策壁钟保持不变。要另从头采集，请使用 `sh "$Q/reproduce.sh" fresh fresh_data fresh_results`，采集扣时随机器负载变化。请在运行前阅读 `$Q/HANDOFF_ZH.md`。
""")
    print(f'archive {dest.name} {len(index)} records {dest.stat().st_size} bytes',flush=True)
def verify(base):
    lines=(base/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        value,path=line.split('  ',1)
        p=base/path
        assert p.resolve().is_relative_to(base.resolve())
        assert hashlib.sha256(p.read_bytes()).hexdigest()==value,path
    print(f'checked {len(lines)} entries')
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='verify':verify(Path(sys.argv[2]))
    elif len(sys.argv)>1 and sys.argv[1]=='stage':
        src=Path(sys.argv[2]);dst=Path(sys.argv[3])
        assert not list(dst.iterdir())
        for item in checked_files(src):
            copy=dst/item.relative_to(src)
            copy.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(item,copy)
    else:
        work=WORK if len(sys.argv)==1 else Path(sys.argv[1])
        build(work,work/ARCHIVE)
