"""Collect reviewed results in the existing B1 Pages worktree and release archive."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from shutil import copy2, copytree
import tarfile

from contract import VIEW_NAMES
from render_site import render


ROOT = Path(__file__).resolve().parents[1]
SLUG = 'dir2_multifreq_debye_weak_core_20261202'
DATASET = 'dir2_debye_confirm_20261202'
PAGE = f'https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/{SLUG}/'
RELEASE = 'https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/dir2-multifreq-debye-20261202'
DOCS = ('REPORT_DIR2_ZH.md','FROZEN_PROTOCOL_ZH.md','THEORY_DEBYE_WEAK_CORE_ZH.md',
        'ASTRA_GATES_ZH.md','ASTRA_VERDICT_ZH.md','NINE_POINT_OPERATOR_ZH.md','REPRODUCE_ZH.md',
        'INDEPENDENT_SOL_RECEIPT_ZH.md','CHAT_HANDOFF.md','DEV_ERRATA_ZH.md',
        'NEON_REVIEW_SUMMARY_ZH.md','GPU_STATUS_ZH.md','GPU_QUEUE_ZH.md')
NUMERIC = ('inherited_axial_audit.json','nine_point_audit.json','nine_point_full_tangent_audit.json',
           'nine_point_small_audit.json','FROZEN_THRESHOLDS.json','gpu_waiter_receipt.json','gpu_cpu_interface_receipt.json','gpu_queue_local_guard_test.json')
SOURCES = ('fine_forward.py','nine_point.py','inherited_axial.py','nine_point_audit.py',
           'nine_point_small_audit.py','gpu_compact_audit.py','gpu_queue.py','gpu_validation.py','run_blind.sh')


def marker_append(path, label, message):
    text = path.read_text()
    marker = f'<!-- {label} -->'
    if marker not in text:
        path.write_text(text.rstrip()+f'\n\n{marker}\n\n'+message.rstrip()+'\n')


def csv_extend(path, rows, existing_key, column):
    with path.open(newline='') as f:
        content = list(csv.reader(f))
    if any(row[column]==existing_key for row in content if len(row)>column):
        return
    with path.open('a',newline='') as handle:
        writer = csv.writer(handle,lineterminator='\n')
        writer.writerows(rows)


def handbook(worktree):
    hb = worktree/'research'/'experiment_handbook'
    source_dir=f'.artifacts/breakthrough_20261202/dir2_multifreq_debye_weak_core'
    repo_dir=f'research/{SLUG}'
    csv_extend(hb/'COHORTS.csv', [[DATASET,'Inv_SLAM DIR2 2026-12-02',
               '二维有损闭壳标量 TM','16 独立正例宿主及六个同壳阴性，每物四配对视图',
               '0.50–3 GHz 五频；96² 独立体积分造数，32² 九点逆算；5%/10% 全环及 180°，三块独立源收',
               'Release 保留原始在线输入、封存预测和离线真值',
               '复数训练、训练推算噪声尺度、阵列编号和公共尺度',
               '未知非均匀有损宿主内弱核的预冻结盲评',
               source_dir,repo_dir,'reproduce.html','blind_scores/signed_scores.csv',PAGE]],DATASET,0)
    names = json.loads((ROOT/'blind/public/schedule.json').read_text())
    csv_extend(hb/'OBSERVATIONS.csv', [
        [DATASET, ident, f'{ident}_{name}', name, f'blind/public/{ident}_{name}.npz',
         '同一独立宿主的孔径和噪声在评分期配对，留出/真值与在线输入分开']
        for ident in names for name in VIEW_NAMES],DATASET,0)
    operator_rows = [
        ['dir2_nine_point_tm','nine_point.py::NinePointTM.solve','Mac CPU',
         '复杂介质紧致 3×3，出站端口与精确转置 Jacobian','组装、一次分解、原频源与转置 RHS、端口装配',
         f'{source_dir}/nine_point.py',f'{repo_dir}/nine_point.py'],
        ['dir2_fine_volume_tm','fine_forward.py::FineTM.forward','Mac CPU',
         '96² 独立 FFT Green 体积分复波算子','背景卷积核、BiCGSTAB 与校验的真残差',
         f'{source_dir}/fine_forward.py',f'{repo_dir}/fine_forward.py'],
        ['dir2_spectral_dbim','code/invert.py::train','Mac CPU',
         '五频平坦、单极、两极、两阶段及逐频对照',
         '等墙钟、所有实际源/转置求解、可信完整候选',
         f'{source_dir}/code/invert.py',f'{repo_dir}/code/invert.py']]
    for row in operator_rows:
        csv_extend(hb/'OPERATORS.csv',[row],row[0],0)
    marker='DIR2_DEBYE_CONFIRM_20261202'
    marker_append(hb/'README.md',marker,f'''## 多频 Debye 与有损壁内弱核

用 `python3 research/experiment_handbook/lookup.py {DATASET} --list-views` 找到 88 个完整观测。固定端口干扰的条件分析与实际盲定位并列报告。 [主报告]({PAGE}) · [交接]({PAGE}handoff.html)''')
    marker_append(hb/'DATASETS_ZH.md',marker,f'''## 五频闭壳异弛豫弱核确认数据

DIR2 的 16 个独立有核宿主已有六件同壳阴性，病灶发生位置与实际浴漂移不进训练。四种视图和五频按宿主配对。 [主报告]({PAGE}) · [复现包]({RELEASE})''')
    marker_append(hb/'OPERATORS_ZH.md',marker,f'''## DIR2 的复对称九点、独立造数与谱 DBIM

`dir2_nine_point_tm` 的普通转置利用 A=Aᵀ，与继承的轴向九点物理扩展分别计时。`dir2_fine_volume_tm` 采用复域独立积分；`dir2_spectral_dbim` 提供五频同墙钟路径。 [算子协议]({PAGE}operator.html)''')
    marker_append(hb/'BASELINES_AND_ERRATA_ZH.md',marker,f'''## 跳频的传统候选与共同目标审计

DIR2 的开发回放修正了把传统末频图和空浴用全带目标重新选优的问题。主跳频按最新完整物理回代的原频前缀回报，另保存全带择优图用作诊断。 [开发勘误]({PAGE}DEV_ERRATA_ZH.md)''')
    marker_append(worktree/'research'/'README.md',marker,f'''## DIR2 多频 Debye 与有损闭壳弱核

五频 TM、真实异弛豫、未知浴漂移、16 正例与六同壳阴性，六条同墙钟反演。 [报告]({PAGE}) · [复现]({PAGE}reproduce.html) · [封存数组]({RELEASE})''')


def site(worktree):
    target = worktree/'research'/SLUG
    target.mkdir(parents=True,exist_ok=True)
    render(target)
    sites = [*DOCS,*NUMERIC,*SOURCES]
    for name in sites:
        destination=target/name
        pending=destination.with_suffix(destination.suffix+'.pending')
        copy2(ROOT/name,pending)
        pending.replace(destination)
    for rel in ('figures','code','independent_sol'):
        copytree(ROOT/rel,target/rel,dirs_exist_ok=True,
                 ignore=lambda p,n: {'__pycache__','AFTER_SEAL_EARLY.json'} & set(n))
    for name, keys in (('blind_scores',('signed_scores.csv','summary.json','OFFLINE_RECEIPT.json',
                     'spatial_and_material_model_oracles.json')),
                       ('development',('DEV_PHYSICS.json','DEV_WIDE_PHYSICS.json','DEV_WIDE_BOUNDED.json','DEV_WIDE_BOUNDED_CERT.json','DEV_WIDE_PHYSICAL_SPHERE.json','DEV_BATH_CONTROL.json','DEV_TAU_CONTROL.json'))):
        d=target/name
        d.mkdir(exist_ok=True)
        for key in keys:
            f=ROOT/name/key
            if f.exists():
                copy2(f,d/key)
    handbook(worktree)


def release(path):
    if not (ROOT/'blind/predictions/SEALED.json').is_file():
        raise ValueError('Complete sealed predictions required')
    include = [*DOCS,*NUMERIC,*SOURCES,'code','figures','blind','blind_scores','development',
               'ORIGINAL_REQUEST.txt','requirements.txt','independent_sol','blind_pipeline.log','dev_training.log','dev_hop_corrected.log','atlas_resume.log']
    include += [p.name for f in ('gpu_dir2_waiter.log','GPU_REMOTE_STATUS.json','GPU_CUDA_AUDIT.json')
                       if (p:=ROOT/f).exists()]
    def approved(item):
        return None if '__pycache__' in Path(item.name).parts or Path(item.name).name in ('.DS_Store','AFTER_SEAL_EARLY.json') else item
    with tarfile.open(path,'x:gz',compresslevel=3,format=tarfile.PAX_FORMAT) as tar:
        for name in include:
            tar.add(ROOT/name,arcname=f'DIR2/{name}',filter=approved)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worktree',type=Path)
    p.add_argument('--tar',type=Path)
    a=p.parse_args()
    if a.worktree:
        site(a.worktree)
    if a.tar:
        release(a.tar)
