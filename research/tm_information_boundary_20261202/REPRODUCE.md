# 从原始端口字典重放 TM 相界

[发布包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tm-information-boundary-20261202) · [冻结合同](FREEZE_ZH.md) · [全波装置与模型](PHYSICS_ZH.md)

发布包中的归档使用相同的根目录布局。在空的复现目录里依次解开三份归档，保留隐藏目录 `.artifacts`。源码与采集包含两种分辨率的元数据、全部封存带噪端口、错位留出、物理对照、脚本和已评分表。主细网场因子包含 16 个主前向状态的复总场。轨迹归档包含主结果、局部控制、共同短校正及多频逐步状态。多频附加尺寸提供材料、洁净场和端口元数据。若要复算这些频点的内部总场，用固定生成器在新的输出目录重建。

```bash
for part in tm-boundary-*.tar.zst
do
  zstd -dc "$part" | tar -xf -
done
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r research/tm_information_boundary_20261202/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
```

原实验在 Apple M4 上将每个数值进程限制到一个库线程；探测与独立的错位留出算子费用另记。每次主反演使用相同 CPU 上限，实际候选选择使用当时已经完成的全波审计。CPU、墙钟、迭代数、接受的步和停因在轨迹 JSON 中。发布包同时保留原始终点与最小已付原频残差的材料。强弱信号和有限歧义都使用四件固定母几何的配对观测。带噪版本、材料和留出分角色读取。

## 重算表、相图和独立解析对照

```bash
python research/tm_information_boundary_20261202/info_spectrum.py --jobs 2
python research/tm_information_boundary_20261202/info_native_resolution.py
python research/tm_information_boundary_20261202/phase_ray.py --jobs 2
python research/tm_information_boundary_20261202/phase_ray.py --side 64 --steps 180 --sizes 4,6
python research/tm_information_boundary_20261202/score_campaign.py --jobs 2
python research/tm_information_boundary_20261202/score_relay.py --holdout --jobs 2
python research/tm_information_boundary_20261202/pair_frequency.py
python research/tm_information_boundary_20261202/summarize.py
python research/tm_information_boundary_20261202/evaluate_summary.py
python research/tm_information_boundary_20261202/figures.py
```

`astra_modal_check.py`、`astra_sphere_witness.py`、`astra_core_tangent.py` 和同目录解析脚本可再算分层圆柱的连续全波解、噪声球见证与导数。有限材料对在 `audit/witness/` 保存改动后材料、原频数据和切线预测。原现场噪声方向、端口顺序及模型差可用 `truth_audit.py verify` 回放。盒顶点的独立斜率证书使用 `python-flint==0.9.0`，运行 `astra_vertex_certificate.py`，所需离散矩阵已随包封存。

## 重新生成与反演

在空的工作目录解包后，可给生成另一个输出路径；下方示范的写法指向默认档案。生成器检测已封存观测并跳过。重跑在线求解器时也应另设结果输出目录，以便保留已发布端点。

```bash
python research/tm_information_boundary_20261202/generate.py --fine-side 144 --check-side 96
python research/tm_information_boundary_20261202/generate.py --sizes .5,.75,1.25,1.5,1.75,2 --fine-side 96 --check-side 0
python research/tm_information_boundary_20261202/generate.py --sizes 3,3.5,4.5,5,5.5 --fine-side 120 --check-side 0
python -m research.tm_information_boundary_20261202.baseline_sweep --case d1p0 --case d2p5 --case d4p0 --case d6p0
python -m research.tm_information_boundary_20261202.baseline_sweep --mode corrected --case d1p0 --case d2p5 --case d4p0 --case d6p0
python research/tm_information_boundary_20261202/oracle_sweep.py
python research/tm_information_boundary_20261202/oracle_sweep.py --perturbation micro --sizes 4,6
python research/tm_information_boundary_20261202/frequency_relay.py --mode anchor --jobs 2
python research/tm_information_boundary_20261202/generate.py --specimen tm01 --sizes .25,.35 --fine-side 96 --check-side 0
python research/tm_information_boundary_20261202/frequency_relay.py --routes '0.5,4;1,4;2.5,4;3.5,4;0.5,6;1,6;2.5,6;3.5,6;5.5,6' --out research/tm_information_boundary_20261202/relay_direct_results
python research/tm_information_boundary_20261202/frequency_relay.py --specimens tm01 --apertures 360 --noises 1 --routes '0.25,4;0.35,4;0.25,6;0.35,6'

```

对封存的两频直跳覆盖单独评分。

```bash
python research/tm_information_boundary_20261202/score_relay.py --holdout --raw research/tm_information_boundary_20261202/relay_direct_results --out research/tm_information_boundary_20261202/results/relay_direct --phase-map research/tm_information_boundary_20261202/results/phase_map.csv
python research/tm_information_boundary_20261202/relay_boundary_grid.py
```

接力的 `primary` 和 `origins` 分别从预登记的两组起点独立盲起跳。 `jumps` 从 0.5λ 逐级接力的真实前缀终点跳到目标频率；`direct` 从单频空气重建的低频端点跳入目标。通过 `--specimens`、`--apertures`、`--noises`、`--finals` 或 `--targets results/phase_map.csv` 选本次对照。后者只按已封存单频六臂的失败入组。不同预算请分输出目录。阶段日志独立保存实际开始、终点、线性预报、回溯和原场残差。若使用压缩复数因子或不同 BLAS 再跑，比较原端口及分类，耗时应按新平台重记。

## 数据表

|表|主要索引与用途|
|---|---|
|`results/phase_map.csv`|完整观测 ID、材料+端口门、初值差和建模差|
|`results/info/regional_tiles12.csv`|原细波导数、按区固定其余或消去可见干扰的维数|
|`results/info/regional_native_fixed.csv`|同反演分辨率物理尺度的区内维数，固定外部|
|`results/info/angular.csv`|角采样尾部及 80 / 40 / 20 角的错位预测|
|`results/phase/summary_n48.csv`|逐个强度扫描的一阶斜率、驻点、变号及核对|
|`results/endpoint_scores.csv`|材料、背景、端口、耗时、原始与纠偏成绩|
|`results/finite_witnesses.csv`|有限改动后的全波差、共同球与实际读数可行性|
|`results/relay_stages.csv`|所有已封存的实际起点、继承和跳频终点|
|`results/relay_boundary_grid.csv`|合并两频直跳与实际多跳接力的高频全败区域，即逐格测试起点、最大通过倍频比和较大/较小失败|
