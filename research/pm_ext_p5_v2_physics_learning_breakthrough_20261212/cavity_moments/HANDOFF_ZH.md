# 复算与独立验收

[报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [全表](TABLES_ZH.md) · [事前合同](FREEZE_ZH.md) · [观测编号](observations.csv) · [来源](EXTERNAL_INPUTS.csv) · [数值白名单](manifest.txt)

## 1　数据和环境

从研究仓库根目录进入，遵照[实验手册](../../experiment_handbook/README.md)、[算子](../../experiment_handbook/OPERATORS_ZH.md)和[基线勘误](../../experiment_handbook/BASELINES_AND_ERRATA_ZH.md)。所需环境为 Python、NumPy、SciPy、PyTorch CPU、threadpoolctl、Matplotlib，图用 DejaVu Sans。代码不依赖云端账户。

- [闭腔母档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209)的 closed_modal 文件夹提供原 6 件。contract.json 和 legal.npz 提供物理、名义码和指定条件入带测量。sealed.npz 只在所有端点和裸阵封存后由离线侧提取名义新码，全部预测封存后才能读取标签或留出观测。
- 新 6 件按 [LOCK.json](LOCK.json) 的种子生成。族 pm_p5_v2_closed_moments_confirmation_20261213，p5mo_3d_01 到 06，每件的三个编号见 [observations.csv](observations.csv)。发布归档中的 confirmation 可直接使用。再使用这一组时须披露其已曝光。
- [第六轮](../cavity_trajectory/REPORT_ZH.md) 的 seal.json、predictions.npz 只供 [history.py](history.py) 在本轮统一封存和评分后作已曝光材料的旧结果参照，不进入本轮主判据或求解。只有新六件和旧六件共 12 件独立材料。

## 2　复演命令

使用新输出目录，避免改写原冻结与证据。下例在一台机器上分目录演示。实际执行时计算机只保留合法求解数据，确认真值在采集完成后传回离线侧并从求解机移除。全部裸阵关闭后由另一侧单独导出名义码。复算时可将采集、求解、导出与评分分机器，保持相对路径。

~~~bash
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
D=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
T="$U/cavity_moments_replay"
A="$J/cavity_moments_replay"
test ! -e "$T"
test ! -e "$A"
mkdir -p "$T" "$A/inputs" "$A/offline"
cp "$U/cavity_moments/"*.py "$T/"
cp "$U/cavity_moments/"{LOCK.json,CLAIM_ZH.md,FREEZE_ZH.md,observations.csv} "$T/"
export P5_CAVITY_INPUT="$A/inputs" PM_MO_OUT="$A" PM_MO_HISTORY="$J/cavity_trajectory"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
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
mv "$A/offline/answer.npz" "$A/confirmation/sealed.npz"
export P5_CAVITY_INPUT="$D"
for step in grade verify provenance history attribution mechanism tables figures
do
    python "$T/$step.py"
done
python "$T/figures.py" diagnostics
~~~

如需复用确认测量，可将 confirm.py 命令换成从原始数值档复制 confirmation 目录。共享模式和装置装配费见 seal.json 与 [scores.csv](scores.csv)。不同 CPU 和库版本可引起最后数位差异，所有原始收据均保留。新机器如有超时应据实列出。

## 3　主线程可直接复核的数组

数值目录为 .artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/cavity_moments。以下路径相对于该目录。不要读入任何密钥或会话文件。

1. materials.json 为 48 份材料封存，bare.json 为两套裸阵封存，seal.json 为名义码加载后的最终预测封存。materials.npz 保存 x、m0、u、fit 与物理轴。predictions.npz 的 ids 对应原六件、再新六件，arms 为 C0、N、D、B。数组 x 与 u 形状分别为 (12,4,6,6,6)、(12,4,12,12,12)，h1 为 (12,4,2,4)，h2 为 (12,4,8,4,4)。H2 只取每码上三角，H1 全取，按观测差复 RMS 除以 .0002。标签与真波字段为 truth、truth_fine、h1_raw、h2_raw。原六件在母库 sealed.npz，新六件在 confirmation/sealed.npz。量化门槛 χ≥.35。
2. 每件每臂有一份对象名和臂名构成的 NPZ。u0、u 保存直接端点与输出，guide、raw_guide 保存投影前后生成的细节引导。field_weights 和 field_scale 可重算神经场。candidates、probes12、probes6、waves 及 trace_json 保存二次解、试探、原波、受理和计时。[verify.py](verify.py) 按全部尝试复核。N 与 B 的 guide 应逐位一致。
3. block_gram.npz 存储 fit、h1、h2 三套形状 (12,216,8,8) 的 C0 块 Gram 矩阵，实虚堆叠并已按单实分量噪声归一。idx 为每块八子元在 12³ C 序的下标。按 [visibility.csv](visibility.csv) 的 active 条件，只对 C0 估计均值严格在 0 和 4 之间的块求能量和。独立核验无需载入求解器。

~~~python
from pathlib import Path
import numpy as np
a = Path(".artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/cavity_moments")
g = np.load(a / "block_gram.npz", allow_pickle=False)
m = np.load(a / "materials.npz", allow_pickle=False)["m0"][:,0]
s = 2*np.indices((2,2,2)).reshape(3,8).T - 1
x,y,z = s.T
h = np.stack((x*y,x*z,y*z,x*y*z),axis=1)
def energy(b):
    e = np.einsum("ij,nbik,kj->nb", b, g["fit"], b) / 8
    return np.sum(e*((m>0)&(m<4)),axis=1)
one,other = energy(s),energy(h)
print(one/(one+other))
~~~

4. double.npz、tangent.npz 为复双精度独立重解和实际预测的线性与非线性变化。tangent 的三项依次是三轴、混合、余项，在同件内相减即可重建端点复波变化。[components.csv](components.csv) 对应带符号误差变化，另有[噪声项](signed.csv)、[材料分项](material_split.csv)。[check_tangents.py](check_tangents.py) 以独立双精度状态、另一路二分投影复核所有细节候选的 KKT，并以显式投影到三维和四维子空间核对块能量。只在额外诊断中对位级相同的共同起点共享场解。
5. [manifest.py](manifest.py) 在原实验目录核对数值白名单、证据维度、封存时间、独立复算误差、脚本语法和文档链接。数值白名单仅列相对路径。新增原件与源码逐一见 [PACKAGE_FILES.csv](PACKAGE_FILES.csv)。母档和已公开源码按原位置独立提供。
