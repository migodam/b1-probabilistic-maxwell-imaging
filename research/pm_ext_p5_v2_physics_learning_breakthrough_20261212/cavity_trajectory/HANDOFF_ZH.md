# 闭腔第六轮复算与交接

[结论](REPORT_ZH.md) · [推导](THEORY_ZH.md) · [事前合同](FREEZE_ZH.md) · [逐件表](TABLES_ZH.md) · [观测 ID](observations.csv) · [完整文件](PACKAGE_FILES.csv) · [数值白名单](manifest.txt)

## 资料和权限

在 [Inv_SLAM 研究仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging) 根目录运行，按[实验手册](../../experiment_handbook/README.md)、[算子与设备](../../experiment_handbook/OPERATORS_ZH.md)、[基线和勘误](../../experiment_handbook/BASELINES_AND_ERRATA_ZH.md)阅读。依赖见 [EXTERNAL_INPUTS.csv](EXTERNAL_INPUTS.csv)。Python 环境使用 NumPy、SciPy、PyTorch CPU、threadpoolctl、Matplotlib 及 DejaVu Sans。代码不需要云端凭据。

- 原组来源为 [3 GHz 高 Q 闭腔母档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209) 的 closed_modal 文件夹。求解只需要 contract.json、legal.npz 的指定观测、名义器件和空场信息。封存两套裸阵后由离线侧从 sealed.npz 只导出 h2_code。完整预测封存后才读取留出和标签。
- 首次确认组六件由 Inv_SLAM 既有 fresh 生成法按 [LOCK.json](LOCK.json) 中的新种子生成。确认归档含独立的 legal.npz、sealed.npz、acquisition.json。复算可优先复用此合法测量。首次评分后该组已曝光，再做参数研究不得继续称为全新确认。
- [register.py](register.py) 可重建按对象的 36 条完整观测 ID。每件只有一个入带数据集和两套特定留出。原组和新组各六个独立对象，五种方法、不同接收与频率、重解不增加独立样本数。另有 18 个新观测 ID 供主项目登记。

## 复算

保留原实验目录和冻结记录。下面从新工作子目录复演。共享机上可把采集、反演、导出设计和离线评分分给不同用户或主机，按相同相对路径拷贝所需白名单。示例为单机分目录复现，建议在专用机上执行。原实验在每阶段转换前实际将新组受保护文件传出、从求解实例移除，未向它提供母库的 sealed.npz。

~~~bash
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
D=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
T="$U/cavity_trajectory_replay"
A="$J/cavity_trajectory_replay"
test ! -e "$T"
test ! -e "$A"
mkdir -p "$T" "$A/inputs" "$A/offline"
cp "$U/cavity_trajectory/"*.py "$T/"
cp "$U/cavity_trajectory/"{LOCK.json,CLAIM_ZH.md,FREEZE_ZH.md,observations.csv} "$T/"
export P5_CAVITY_INPUT="$A/inputs" PM_TR_OUT="$A"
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
for step in grade verify provenance attribution mechanism tables figures
do
    python "$T/$step.py"
done
python "$T/figures.py" diagnostics
~~~

若用封存的确认测量，将 confirm.py 命令换成复制原始 confirmation 目录。复算不覆盖原报告。需要逐位核对时，先看各臂内部的共同起点，再看不同硬件间的连续变化，避免把最后一位差异当成新算法。

## 核验位置

1. [online.py](online.py) 单线程按预注册循环顺序从零运行 60 份。每臂每件 NPZ 含原波复数、初末材料、每次候选、已接受和拒绝的真实材料、轨迹余项、网络采样与权重、初末开路 S 和 JSON 试探记录。共同计时不允许复用另一臂解或网络。机械记录在 [trajectory.csv](trajectory.csv)、[quadratics.csv](quadratics.csv)、[guidance.csv](guidance.csv)。
2. 数值档先有 materials.json 和 materials.npz，后有 bare.json 和 bare.npz，再导出 nominal.npz。由 [forecast.py](forecast.py) 生成 predictions.npz 和 seal.json 才有完整预测。计时按各自实际耗时加完整共享装配费，真实批量摊销另列。导入库、写档、传输、数据合成、评分和独立双精度重解单列在求解之外。
3. [grade.py](grade.py) 和 [verify.py](verify.py) 检查封存顺序和入带轨迹，复算严格受理、起点、器件加载、余项、权矩、材料误差及时间。H1 为 2×4，H2 存储 8×4×4 且按每码独立上三角评分。 [provenance.py](provenance.py) 从随机种子重生成新组材料、器件、码本与噪声，实现级复核见 [generator.csv](generator.csv)。
4. [double.py](double.py) 只需要公开装置、入带和已封存端点。在单独复双精度物理路径上复算数据曲率以及两套留出，保存 double.npz、tangent.npz，并给出[独立误差](precision.csv)。其历史兼容字段 polar_diag 只用于导出辅助坐标审计，未用于求解或判决。 [attribution.py](attribution.py) 和 [mechanism.py](mechanism.py) 复核实际波差的方向、相对数值误差、细节和均值分量，以及同前缀的材料变化。
5. [check_tangents.py](check_tangents.py) 在预测封存后独立复算全部已受理 12³ 转移以及每个细节候选的切线和投影 KKT。只在此项离线复核中，共同均值的逐位一致状态才共享双精度求场。结果见 [逐步切线](replayed_steps.csv) 和 [重解精度](relinearized.json)。
6. [manifest.py](manifest.py) 检查原始发布目录中的完整文件数、收据、表格行数、报告链接及路径安全。manifest.txt 每行是相对数值目录的单个文件，供主线程归档。原始母库输入另取，私有会话及中间传输包排除。
