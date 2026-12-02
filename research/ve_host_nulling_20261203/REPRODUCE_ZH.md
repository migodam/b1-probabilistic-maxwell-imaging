# 复现宿主消零与原端口门控

[完整复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/ve-host-nulling-20261203) · [主报告](GATE0_GATE1_REPORT_ZH.md) · [交接](CHAT_HANDOFF_ZH.md)

解包到空的 Inv_SLAM 结构或使用已有工作区。压缩包保留从项目根开始的相对路径。合成输入、原端口配对、波束、材料轨迹、原端口审计和第三方依赖入口均可从包内取得。Fresnel 官方原始测量从论文补件传播，解压的实测结果含本轮模型输出、端口分折和逐案指标。需要重跑实测时，取官方 2005 补件里的 FoamDielIntTM.exp 与 FoamTwinDielTM.exp，放到 research/delegated/a2_literature/data/2005_iop_21_6_S09/。先进入解包项目根。 [官方实验和补件入口](https://doi.org/10.1088/0266-5611/21/6/S09)

原运行用 Mac Apple M4、单进程单线程 BLAS、Python 3.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。用项目已有 Python 或在新的虚拟环境安装 numpy、scipy、matplotlib、threadpoolctl。图采用 Agg 后端。墙钟入口依机器和并行占用变化，发布判断使用封存候选重新评分。

## 读取封存结果

| 文件或目录 | 含义 |
|---|---|
| results/gate0_scores.json | 14 个阳阴观测、r=1/3、全谱、真场焦比、估计及精确应力、10% 噪声、已知模板差异、原训练与双留出 |
| results/*__beams.npz | 盲单位功率 A、广义谱、原带噪训练右乘 KA 和宿主残差 |
| raw/ 与 output/raw/ | 单频及五频评分侧参考物理、完整端口、细网格真场和有限差异。隔离的 online/ 与 output/online/ 只提供盲束需要的字段 |
| gate1_single/scores.json 与 gate1_single/ | 单频半环四臂，逐次已付训练预测、候选材料、原训练和盲留出 |
| gate1_multiband/SCORES.json 与 gate1_multiband/ | 无损五频四臂、补充混合臂、原训练全部检查与未消元模型独立重解 |
| gate1_fresnel/held_port_scores.csv | 48 条实测逐案分数，包含训练、仅留源、仅留收、双留出与标称物性形貌。predictions/ 含数字材料和原始审核历史 |
| COST_LEDGER.json | 生产、试跑、审计的各自计费范围，标注任何没有独立测量的时间 |

## 从冻结复场复算 Gate-0

在解包副本运行，生成输出时会替换此副本的相同路径。工作区复跑可先制作独立副本。Gate-0 两条构造入口可以并行，门控评分需等两组都结束。

```bash
w=.artifacts/isp_xudong_20261203/dir2_virtual_exp_nulling
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

python "$w/gate0_single.py"
python "$w/gate0_multiband.py"
python "$w/gate0_score.py"
python "$w/astra_gate0_audit.py"
python "$w/figures_gate0.py" --gate0-only
```

只重算指标和波束时从 gate0_score.py 开始。Astra 独立程序使用 Cholesky 及直接迹商更新，校验原始数组、源子空间和端口上界。单频半环及五频无损是冻结的 Gate-1 条件。各档的阳性、阴性独立粗解。以父档噪声方向校准训练域 10% 的子观测来自明确的合成步骤，并通过原档精确回放核对。 [实验合同](FROZEN_GATE_ZH.md)

## 从冻结盲波束复跑 Gate-1

```bash
python "$w/gate1_single.py" --budget 15
python "$w/figures_gate0.py"

python "$w/gate1_multiband.py"
python "$w/gate1_multiband.py" --blend-only
python "$w/gate1_multiband_score.py"

python "$w/gate1_fresnel/run_fresnel_gate1.py" --prepare --workers 4 --budget 22
python "$w/gate1_fresnel/score_fresnel_gate1.py"
python "$w/gate1_fresnel/audit_tangent.py"
python "$w/astra_gate1_audit.py"
```

实测脚本从原始记录再分出训练和离线全端口的两份文件。offline 中的复场仅供封存后评分。相同物体的三折仍为配对。原先发布的单频与五频父实验可单独追溯。 [单频宿主档案](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/host-decoupled-weak-target-20261202) · [多频父档案](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/multifrequency-loss-dispersion-20261202) · [实测校准与原 DBIM 对照](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/)

## 名称与入口

```bash
python research/experiment_handbook/lookup.py ve_host_nulling_tm_single_20261203 --list-views
python research/experiment_handbook/lookup.py ve_host_nulling_ld26_20261203 --list-views
python research/experiment_handbook/lookup.py ve_host_nulling_fresnel_20261203 --list-views
python research/experiment_handbook/lookup.py --operator ve_host_nulling_train_right_multiply
```
