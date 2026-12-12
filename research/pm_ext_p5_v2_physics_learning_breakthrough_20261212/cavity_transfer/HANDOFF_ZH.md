# 独立复核与复演

[主报告](REPORT_ZH.md) · [全部端点](TABLES_ZH.md) · [理论](THEORY_ZH.md) · [冻结](FREEZE_ZH.md) · [观测登记](observations.csv) · [数值白名单](manifest.txt) · [外部依赖](EXTERNAL_INPUTS.csv)

## 1　现有数组的最短复核

本轮数值目录是 .artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/cavity_transfer。共享代码和母档沿用原仓库相对路径。下面只依赖 NumPy，直接从原始复波及材料重新判定 B 与四个对照。R 是已曝光重放，T 是本轮首次确认。二次使用 T 时须标成已曝光。

~~~python
from pathlib import Path
import json
import numpy as np
a = Path('.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/cavity_transfer')
old = Path('.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal')
s = json.loads((a/'seal.json').read_text())
assert s['prediction_seal'] and len(s['rows']) == 60
p = np.load(a/'predictions.npz', allow_pickle=False)
assert list(p['arms']) == ['C0','N','D','I','B']
ok = {(r['object_id'], r['arm']) : r['eligible'] for r in s['rows']}
ii,jj = np.triu_indices(4)
def scores(x,y):
    m = x >= .35
    n = y >= .35
    return (np.linalg.norm(x-y)/np.linalg.norm(y),
            (m&n).sum()/max((m|n).sum(),1))
def wave(x):
    return np.sqrt(np.mean(np.abs(x)**2))/.0002
for g,folder in enumerate((old,a/'confirmation')):
    t = np.load(folder/'sealed.npz', allow_pickle=False)
    counts = np.zeros((4,2),int)
    for k in range(6):
        i = 6*g+k
        obj = p['ids'][i]
        def row(j):
            a1 = p['h1'][i,j] - t['h1_raw'][k]
            a2 = p['h2'][i,j] - t['h2_raw'][k]
            fine = scores(p['u'][i,j], t['truth_fine'][k])
            coarse = scores(p['x'][i,j], t['truth'][k])
            return np.array((wave(a1),wave(a2[:,ii,jj]),*fine,*coarse))
        for j in range(4):
            d = row(4)-row(j)
            valid = ok[obj,'B'] and ok[obj,p['arms'][j]]
            valid &= np.linalg.norm(p['u'][i,4]-p['u'][i,j]) > 1e-10
            waves = valid and max(d[:2]) < 0
            total = waves and max(d[2],d[4]) <= 0 and min(d[3],d[5]) >= 0
            counts[j] += [waves,total]
    print('RT'[g], p['arms'][:4], counts)
~~~

## 2　相干度量和拟合轨迹

metric_tangent.npz 按 fit_0 到 fit_11、h1_0 到 h1_11、h2_0 到 h2_11 给出独立复双精度重解的 C0 端口导数，形状为复数个数 × 可动块数 × 8。每个数组已经除以单实分量噪声标准差。它们按十二件原顺序排列，内容在本轮 60 个预测全部封存后才生成。只取 fit 可以核验拟合目标。以下代码接续上一段，在不依赖求解器、也不使用真值的情况下复核全部 1560 个状态的细格能量、梯度与迹。使用按块和按通道显式求和，区别于在线的单精度 PyTorch 运算。

~~~python
jac = np.load(a/'metric_tangent.npz', allow_pickle=False)
for i,obj in enumerate(p['ids']):
    J = jac['fit_'+str(i)]
    K = J-J.mean(axis=2,keepdims=True)
    tau = np.linalg.norm(K)**2
    assert tau > 0
    for arm in ('I','B'):
        x = np.load(a/(obj+'_'+arm+'.npz'),allow_pickle=False)
        np.testing.assert_allclose(x['metric_trace'],tau,rtol=1e-7)
        e = x['metric_error'].astype(float)
        pred = np.einsum('nbd,tbd->tnb',K,e)
        full = (abs(pred.sum(2))**2).sum(1)/tau
        block = (abs(pred)**2).sum((1,2))/tau
        point = x['metric_coarse'].astype(float)
        m = x['m0']/max(.05,x['m0'].max())
        d = x['chi_diag']
        w = np.clip(np.sqrt(d/d.mean()),.25,4)*(1+2*m)
        base = point**2@(w/w.sum())
        total = base+(full if arm=='B' else block)
        ref = np.stack((base,full,block,total),axis=1)
        np.testing.assert_allclose(ref,x['metric_path'],atol=2e-5,rtol=0)
        q = pred[-1]
        r = q.sum(1,keepdims=True) if arm=='B' else q
        grad = 2*(K.conj()*r[:,:,None]).sum(0).real/tau
        assert np.linalg.norm(x['metric_grad']-grad)/np.linalg.norm(grad) < 1e-4
~~~

各件各臂的 NPZ 都含拟合输入状态、C0 和最终材料、所有试探材料及其上三角波、受理状态、二次候选、线性变化及非线性余项、原始引导与盒内引导。三种神经臂保留权重和尺度，I 与 B 另存初始化到第 64 步后的全程误差。双精度审计见 double.npz、tangent.npz、block_gram.npz 和 finite_waves.npz，后者保留方向 d、端口正负扰动 plus 和 minus、实堆叠 tangent、单实分量 noise 和步长 h。按 (plus−minus)/(2h·noise) 比较导数。逐件见[有限差分表](tangent_check.csv)、[训练复核](independent.csv)、[全波复核](precision.csv)和[时间收据](scores.csv)。

## 3　重新反演的命令

按[手册](../../experiment_handbook/README.md)、[算子](../../experiment_handbook/OPERATORS_ZH.md)和[勘误](../../experiment_handbook/BASELINES_AND_ERRATA_ZH.md)安装 Python、NumPy、SciPy、threadpoolctl、PyTorch CPU 和 Matplotlib。解开[母档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209)的 closed_modal 部分。history.py 单独依赖已曝光旧件的第七轮 seal.json、predictions.npz，只在本轮封存评分后用于历史参照。使用新输出目录，保留原封存证据。

~~~bash
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
D=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
T="$U/cavity_transfer_replay"
A="$J/cavity_transfer_replay"
test ! -e "$T"
test ! -e "$A"
mkdir -p "$T" "$A/inputs" "$A/offline"
cp "$U/cavity_transfer/"*.py "$T/"
cp "$U/cavity_transfer/"{LOCK.json,CLAIM_ZH.md,FREEZE_ZH.md,observations.csv} "$T/"
export P5_CAVITY_INPUT="$A/inputs" PM_TF_OUT="$A" PM_TF_HISTORY="$J/cavity_moments"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
cp "$D/contract.json" "$A/inputs/"
python "$T/freeze.py"
python "$T/confirm.py"
mv "$A/confirmation/sealed.npz" "$A/offline/answer.npz"
cp "$D/legal.npz" "$A/inputs/"
python "$T/online.py"
mv "$A/offline/answer.npz" "$A/confirmation/sealed.npz"
P5_CAVITY_INPUT="$D" python "$T/nominal.py"
mv "$A/confirmation/sealed.npz" "$A/offline/answer.npz"
python "$T/forecast.py"
python "$T/double.py"
python "$T/check_tangents.py"
python "$T/mechanism.py"
mv "$A/offline/answer.npz" "$A/confirmation/sealed.npz"
export P5_CAVITY_INPUT="$D"
for step in grade verify provenance history attribution code_split tables figures
do
    python "$T/$step.py"
done
python "$T/figures.py" diagnostics
~~~

若直接复用已登记确认测量，将 confirm.py 一行换为复制 confirmation 目录。上例用本地隔离目录展示流程。正式运行把新件真值文件送回独立评分机并从求解机删除，原六件真值文件从未交给求解机。nominal.py 在评分机验证材料和裸阵关闭后只提取 H2 码本。forecast.py 封存带载波后，复双精度审计可与评分并行。机器差异会影响耗时和最后数位，任何超时均应原样保留。

## 4　文件边界

- 六件新增观测的族名为 pm_p5_v2_closed_transfer_confirmation_20261213，物体为 p5tf_3d_01 至 06，每件含 /confirmation/p4_k20_s75_r2_l1、/confirmation/h1、/confirmation/h2。现已曝光，全部保留。旧件来自 pm_highq_parasitic_20261209_closed_modal。
- [manifest.py](manifest.py) 对正式报告和数据做结构、独立误差、封存时间与文档本地链接检查。[manifest.txt](manifest.txt) 每行一份数值文件，相对本轮数值目录。[PACKAGE_FILES.csv](PACKAGE_FILES.csv) 逐一列出源码、图表及数值的仓库根相对路径。共享输入及历史参照不重复打进本轮数值包。
