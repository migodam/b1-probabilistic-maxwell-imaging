# 从封存端口和材料轨迹复算

[下载本轮完整复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/host-decoupled-weak-target-20261202) · [研究交接](CHAT_HANDOFF.md) · [冻结合同](FROZEN_DESIGN_ZH.md)

解包保留 `research/` 与 `.artifacts/` 的相对位置。本轮使用 Apple M4、Python 3.13、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2。各进程只用一条 BLAS 线程。重跑的进程时间和相应的 CPU 前缀可以小幅变化，已保存的原始计费是发布版裁决的依据。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib threadpoolctl markdown latex2mathml

export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=research/host_decoupled_weak_target_20261202
work=.artifacts/host_decoupled_weak_target_20261202
parent_tm=research/tm_scattering_pathology_20261202
parent_ld_src=research/multifrequency_loss_dispersion_20261202
parent_ld_data=.artifacts/multifrequency_loss_dispersion_20261202

python "$study/score_single.py" --workers 2
python "$study/host_mechanism.py" --workers 3
python "$study/score_multi.py" --workers 2
python "$study/figures.py"
```

## 从已冻结的训练复场重新反演

用新输出目录重跑，避免覆盖计费原件。`data/public` 的单频 NPZ 含训练布局、原频、网格、带噪端口及噪声强度。六频版保存原训练源接的复场。`data/private` 单独含真值、洁净端口、成对删除、原频内部场和留出。离线脚本读取两类数据及已固定输出。

```bash
mkdir -p "$work/rerun/single" "$work/rerun/multi"
python "$study/run_single.py" "$work"/single/data/public/*.npz \
  --output "$work/rerun/single/runs" --steps 200 --workers 4 \
  --methods host_projected host_identity joint_gn tsom csi cie_hard cie_soft dbim born
python "$study/multifrequency.py" "$work"/multi/data/public/*.npz \
  --out "$work/rerun/multi/runs" --calls-per-frequency 64 --workers 2
```

配对观测的必要父轮数据已一并附上。需要从头生成时，用 `--tm` 指向含单频 `data/` 的父目录，用 `--ld-src`、`--ld-data` 指向多频源代码和父 `observations/` 上一级。将本轮 `--work` 设为新路径。六频父轮 41 个系数中心的对照从随附已存 `multi/prior_probe/spectra/` 数组复算。

```bash
python "$study/data_replay.py" single --work "$work/rerun" --tm "$parent_tm"
python "$study/data_replay.py" multi --work "$work/rerun" --ld-src "$parent_ld_src" --ld-data "$parent_ld_data"
python research/multifrequency_loss_dispersion_20261202/spatial_probe.py "$work/multi/prior_probe"
```

[单频父轮代码与观测](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tm-scattering-pathology-20261202) · [六频父轮代码与观测](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/multifrequency-loss-dispersion-20261202)

## 独立复算与原数组

```bash
python "$study/review_fine.py" --prior "$parent_tm"
python "$study/review_paths.py" --prior "$parent_tm"
python "$study/review_stage.py" --runs "$work/single/runs" --packs "$work/single/data/public"
python "$study/review_multiband.py" --root "$work/multi" --compare "$work/multi/scores/closed_shell_debye__h50_scores.json"
```

重放历史评分与文献公布值比较由 `review_paths.py` 读取父轮的 `data/`、`runs/`、`results/erasure.csv` 与 `results/gradients.csv`。独立 96² 实现另读取 `results/detectability.csv` 以核对已公布差分。历史反事实全量重算 `host_mechanism.py` 使用本轮同机重跑的经典路径。

| 证据 | 文件 |
| --- | --- |
| 单频全部原频状态、两类白化梯度、实际和提议材料增量、宿主掩膜及计费 | `$work/single/runs/*.npz` 与 [在线实施](IMPLEMENTATION_NOTES_ZH.md) |
| 同费／最长逐例评分、逐步突出度、全局阴性扫描 | [终点](results/single_scores.csv) · [轨迹](results/single_prominence.csv) · [阴性](results/single_false_components.csv) |
| Stage 1 逐项裁决及复核 | [主流程](results/stage_gate.json) · [独立审阅](REVIEW_ZH.md) |
| 固定材料的强、弱／空气、背景和噪声逐步分账 | [同态反事实](results/matched_state_projection.csv) · [有限宿主错配](results/finite_host_mismatch.csv) |
| 六频拟合记录、频谱余量、盲图和独立端口 | `$work/multi/runs/` · `$work/multi/scores/` · [条件及评分](results/multifrequency.json) |

网页由 `python "$study/render_report.py"` 渲染。独立 Neon CLI 在专用项目重新读了三条证据，核实闭壳满环 $d=62.243000024242455$、局部 EIT 原文摘要与单频 Jacobian。第一条较长 CLI 在打印时限没有成稿，短复查获得可用输出。报告中的方向、线搜索与宿主泄漏均由本轮 Python 数组裁定。
