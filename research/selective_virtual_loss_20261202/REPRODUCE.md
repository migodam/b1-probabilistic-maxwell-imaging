# 复现材料选择性虚损的第一阶段

证据包在解压后保留本项目相对路径。包内有 16 份盲拟合复场、8 份独立离线标签、16×25 个各五臂的已知形状起点、各档盆的格点原数组、240 条盲反演的原频候选和复数端口、逐例计时和独立复算。父研究的少量源码及输入子集随包提供，足够重建采集、历史复播和父结果核验。逐步像素、电流和场的盲轨迹由下面的程序生成，本轮执行的完整轨迹留存在项目外置盘。 [代码与冻结证据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/selective-virtual-loss-20261202)

## 重放摘要和图

```sh
task=selective_virtual_loss_20261202
src=research/$task
art=.artifacts/$task
stage=$art/stage1
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r "$src/requirements.txt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$src/figures.py" "$stage" "$stage/score" "$art/review" "$src/figures"
```

原频材料终点图使用 εᵣ=1–8 的统一色标。完整逐例 CSV 提供原频训练、源留出、收留出、双留出、全图和内部 L²、背景 RMS、弱区/空气缺口、IoU、停机、原频候选有效剂量和费用。 `Y_selected_original` 保存所有归档端口的干净复场预测，私有档案中的 `Y_clean` 用于离线评分。 [逐例得分](results/stage1_scores.csv) · [晋级判据](results/stage1_gates.json)

## 从冻结输入重算

包或工作区的 `stage1/public/` 提供反演可读字段。手册中的完整观测 ID 在数组文件名之前增加 `svl26_`，并保留每视图的父档案 ID。本轮固定使用 Apple M4 单线程 BLAS 计进程 CPU。在相同输入和同一更新点的原频重解应在数值容差内一致。按 CPU 截断，换机器、BLAS、装配耗时或同机竞争会改变截止时接纳的最后若干候选。用发行包中的既有端点和时间重放本报告的定量裁决。

```sh
left="$art/rebuilt"
python "$src/check_stage1.py"
python "$src/prepare_observations.py" "$left"
python "$src/run_stage1.py" --public "$left/public" --output "$left/runs" --workers 5 --resume
python "$src/microscope.py" "$left" --workers 2
python "$src/replay_ld26.py" .artifacts/multifrequency_loss_dispersion_20261202 "$left/historical"
python "$src/check_astra_theory.py" "$left" "$left/astra"
python "$src/check_cie_spaces.py" "$left" "$left/astra/cie_space_spectra.csv"
python "$src/cpu_restarts.py" "$left" "$left/astra/microscope_paid_cpu.json"
python "$src/stage1_cost.py" --public "$left/public" --runs "$left/runs" --output "$left/cost" --require-complete
python "$src/score_stage1.py" "$left" "$left/score" --compact
python "$src/independent_stage_audit.py" "$left" "$left/review" --runs "$left/runs" --microscope "$left/microscope"
python "$src/figures.py" "$left" "$left/score" "$art/review" "$left/figures"
```

完整盲轨迹会占用数 GB。全轨迹独立审计读取上面重跑生成的 `runs/`，也可以在原工作区读取该轮实际保存的 `stage1/runs/`。发行件内的 `score/compact/` 保留原频端点及其候选和计费，可直接重放统计与制图。逐像素状态验证从训练端口、冻结掩码、原频介电常数和模型方程独立重算。父项目另可从各自发布页取回完整输入。 [多频 LD26](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/multifrequency-loss-dispersion-20261202) · [六件 TM 病理](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tm-scattering-pathology-20261202)

## 数组位置

| 要核的量 | 路径 |
| --- | --- |
| 拟合口与未见口、模型/真值来源及配对噪声 | `stage1/manifest.json`、`stage1/public/`、`stage1/private/` |
| 各剂量两种数据的成本面、真盆份额与自由复局部剖面 | `stage1/microscope/*.npz`、`*.json` |
| 历史 3 GHz 极小、条件灵敏度与同预算退火 | `stage1/historical/ld26_*.npz`、`stage1/historical/ld26_replay.json` |
| 真实 CPU 纳秒截止的已知形状对照 | `astra/microscope_paid_cpu.json` |
| 选出的原频候选、已付费检查点、原模型回代与 raw | `stage1/score/compact/*.npz` 和 `stage1/score/maps_stage1.npz` |
| CIE 电流空间与所有审计的截止时刻 | `stage1/cost/stage1_cie_current_space.csv`、`stage1_realized_prefix.csv`、`stage1_terminal.json` |
| 独立支撑求解、真空梯度、谱与审计读回 | `review/` 和 [独立复算说明](INDEPENDENT_REVIEW_ZH.md) |

正演是二维标量 TM。反演环的空气为无损，模拟的临时材料虚损为被动。几何在显微镜和离线评分中使用，线上三种求解器只读 public。第二阶段若未过预先冻结门槛，没有新标本、暗室和总体置信区间可以复放。 [实验合同](FROZEN_GATES_ZH.md)
