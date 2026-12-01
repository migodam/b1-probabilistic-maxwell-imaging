# Track 1 复现、观测与核验

本地工作树和发布包使用相同相对目录。发布包的合成观测、算子、参考材料、留出复场、封存候选和费用脚本均可独立解包。Fresnel 原作者测量由复算者从作者站点获取，再本地恢复与本轮相同的训练、双留出和校准。归档分别保管材料真值和在线观测。在线入口只打开公开训练字段。统计、绘图和独立端口评估从封存的产物开始。 [代码、原候选和证据归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/carve-track1-algebraic-cie-20261201)

## 软件与原测量

在 Inv_SLAM 根目录或归档解压根执行。原运行用 Mac M4、Python 3.13、NumPy 2.5.3、SciPy 1.18.1、PyTorch 2.14.0、Matplotlib 3.11.1。所有壁钟默认单线程每进程，切换平台后重新计时。以下 `PY` 在现有工作树可替换为 `Gaussian/.venv_nn/bin/python`。

```bash
PY=python3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=.artifacts/carve_isp_20261201/track1_algebraic_carve_cie
part1=.artifacts/va_cie_tap_20261201/part1_current_space
```

获取 2001 的 `dielTM_dec8f.exp`、`twodielTM_8f.exp` 与 2005 的 `FoamTwinDielTM.exp`、`FoamDielIntTM.exp`、`FoamDielExtTM.exp`。原始测量和相应双留出仅在本地恢复。原工作树如已具 `offline_local` 可直接复算。 [2001 源站附件](https://iopscience.iop.org/article/10.1088/0266-5611/17/6/301/data) · [2005 原论文](https://doi.org/10.1088/0266-5611/21/6/S09) · [Fresnel 数据站](https://www.fresnel.fr/3Ddatabase/)

```bash
PYTHONPATH="$part1" "$PY" -B -m fresnel_restore \
  --raw-2001 /path/to/fresnel2001 --raw-2005 /path/to/fresnel2005 \
  --bundle "$part1/inputs/archive" --offline "$work/data/fresnel_restored"
export VA_PART1_FRESNEL_RESTORED="$PWD/$work/data/fresnel_restored"
```

`ROSTER.json` 冻结完整观测 ID。`prepare_track.py fresh` 可复算 8 个新材料及三个噪声/孔径视图。归档已带新件生成输出、最初 Part 1/Part 2 使用的源程序及本轮输入。`prepare_track.py austria` 在完整工作树中用 TOP 的原网格和材料补采独立端口。发布包含对应细网格已验收数据。6λ 归档为逐元素相同的 6λ 单频键及原文件必要的元数据，评估原来的 16 个未见源。

## 复算已发布的封存结果

```bash
"$PY" -B "$work/score_track.py" "$work/runs/confirmation" "$work/replay_scores" --workers 4
"$PY" -B "$work/analyze_track.py" "$work/runs/confirmation" "$work/replay_scores" "$work/replay_analysis"
"$PY" -B "$work/plot_track.py" "$work/runs/confirmation" "$work/replay_scores" "$work/replay_analysis" "$work/replay_figures"
"$PY" -B "$work/verify_carve.py"
"$PY" -B "$work/verify_contraction.py"
```

`SCORES.csv` 的 `allocated` 用冻结壁钟配额，`matched_wall` 用对应观测各臂最短实付前缀，`matched_fft` 用共同已经支付的 FFT 二维变换计数再筛一次。后者保留不同 LU、RHS、谱分解和材料动作费用。报告的材料置信区间先按独立材料合并重复条件。暗室按实物配置合并，并分别看未见源和未见收。R0 与 R1 及确认时 VL 剂量已计时，运行快照漏记的变换在离线算子预算复算中恢复 `1+2 N_s`，原始计数和加项各有一列。

## 重跑在线主矩阵与共同末端校正

在工作树或解压版中运行。重跑 R2 使用归档中的主快照，可以指定新输出目录以保留已有证据。同一过程中每个观测逐臂计费并轮转顺序。主矩阵盖章前，正式数据评分入口拒绝继续。重跑后在自己机器的实际计时时刻重新选材料，因此 wall 前缀可能与归档不同。

```bash
"$PY" -B "$work/run_track.py" confirmation r2 "$work/replay_confirmation" \
  --workers 5 --wall 16 24 50 --updates 120 --audit-stride 18 \
  --code-from "$work/runs/confirmation/code" \
  --arms hard_cie nie soft_cie vl_soft_cie som dbim carve carve_air
"$PY" -B "$work/correct_track.py" "$work/replay_confirmation" "$work/replay_corrected" --workers 4
"$PY" -B "$work/score_track.py" "$work/replay_corrected" "$work/replay_corrected_scores" --workers 4
```

在 `runs/r0`、`runs/r1`、`runs/r2_dev` 的 `RUN_START.json` 查询每轮参数。`run_track.py development` 采用这些参数及对应 `--code-from`，在新输出目录重跑。R1 的 `replay_dependencies` 保存冻结时从同任务目录导入的 `carve_refinements.py`。程序在 `--code-from` 同级自动找齐这项依赖。R2 的先例权重对照使用 `runs/dnie_weight/code` 与该目录的 `RUN_START.json`。`D_NIE_WEIGHT_ZH.md` 给出该臂变换和固定石胚对比的原义。

补充的刷新试验和严格总电流对齐均使用正式材料合同。可直接以 `runs/refresh_confirm` 和 `runs/aligned` 的封存候选替换下列重跑目录。对齐臂与 Soft-CIE 另提供相同已付壁钟及 FFT 变换前缀的材料统计。

```bash
"$PY" -B "$work/run_track.py" refresh_confirm r2 "$work/replay_refresh" \
  --workers 3 --wall 16 24 50 --updates 120 --audit-stride 18 \
  --code-from "$work/runs/refresh_confirm/code" \
  --arms carve carve_no_refresh carve_dnie_weight
"$PY" -B "$work/run_track.py" confirmation r2 "$work/replay_aligned" \
  --workers 4 --wall 16 24 50 --updates 120 --audit-stride 18 \
  --code-from "$work/runs/aligned/code" --arms carve_common_origin
"$PY" -B "$work/score_track.py" "$work/replay_aligned" "$work/replay_aligned_scores" --workers 3
"$PY" -B "$work/compare_alignment.py" "$work/replay_scores" "$work/replay_aligned_scores" "$work/replay_aligned_analysis" \
  --primary-run "$work/replay_confirmation" --aligned-run "$work/replay_aligned"
```

## 独立验证和原记录

- `verification/solver_algebra_and_selection.json` 记录 12² 独立显式复算及候选选择资格，含差分 Green、接收、伴随、R2 坐标与有限差分梯度。
- `verification/SIGNED_CONTRACTION_GRID.json` 保存一个独立二维 TM 核和不同带符号盒的复数移位最优检查。
- `verification/FRESNEL_MASKS.json` 逐条件记录双方冻结留出及与训练的互易边交集。`verification/PUBLIC_INPUTS_SHA256.json` 记录在线端口及波算子逐元素指纹。
- `verification/CONFIRMATION_AUSTRIA_FRESNEL_REPLAY.json` 等 `*REPLAY.json` 为原网格 NumPy/SciPy 单独复算，部分大格保留原电流见证和支撑消元回放。使用 `verify_baselines.py --help` 查看采样核验入口。
- `runs/*/predictions` 含原候选数组、训练端口预测、逐源残差、同机费用和停止。`scores/*/heldout_predictions` 保存从封存材料重新计算的端口输出和掩码。原材料、对应读数与拟合在不同文件。
- `FREEZE_ZH.md` 记录物理主张与主要裁决门。`PROVENANCE_ZH.md` 记各父档案、原作者、基线适配与超出共同条件的原论文设置。理论及轮次记录在 `THEORY_ALGEBRA_CARVE_ZH.md` 和 `THEORY_ROUNDS_ZH.md`。
