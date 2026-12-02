# 复现入口

在 Inv_SLAM 项目根目录运行。保持冻结观测、共同初始化、误差、掩码和原频 Green。报告列出了可恢复性证据及完整观测 ID。

本轮使用 macOS 26.6.2 arm64、Apple M4、24 GiB、Python 3.13.13。各作业单线程 BLAS 和 FFT。各条件的方法顺序由冻结 case ID 打乱，同一进程串行。不同对象的批次可以同时占用机器。墙钟触发时最后付费步可能随调度变化。复算固定代数和评分终点时采用封存结果。依赖 NumPy、SciPy、Matplotlib 和 threadpoolctl。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
BIN=Gaussian/.venv_nn/bin/python
ROOT_STUDY=.artifacts/operator_fixedpoint_isp_20261202
~~~

## Gate-0

[精确有限窗谱、角谱误差界、正演先验及命令](spectrum/REPRODUCE_ZH.md) · [解析全波数据与 1,352 条搜索复放](basin/REPRODUCE.md)

Cayley 谱脚本调用项目中的 base_polarization_20261202、tm_information_boundary_20261202 与 tm_scattering_pathology_20261202 物理入口。解析案例为本轮新生成，先计算连续解、可恢复性和 Jacobian，再运行格点。局部投影通过独立稠密 KKT 条件复放。

~~~sh
"$BIN" "$ROOT_STUDY/gate1/validate_projectors.py"
~~~

## Gate-1 的冻结输入

| 来源 | Inv_SLAM 工作区中使用的位置 | 原来源 |
| --- | --- | --- |
| 认证闭壳、Austria、历史 Fresnel 折叠 | .artifacts/breakthrough_20261202/dir3_sampling_routed_ap/data，同父项目 results/audit 与 results/main | [方向 3 复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir3_sampling_routed_ap_20261202/reproduce.html) |
| 分离弱柱、闭壳弱核及纯宿主阴性 | .artifacts/host_decoupled_weak_target_20261202/single/data | [父轮复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/host_decoupled_weak_target_20261202/reproduce.html) |
| 8λ multiring 的 0020 和 0024 | .artifacts/va_cie_tap_20261201/part2_large_scale_engine/dataset_multiband | [Part 2](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part2_large_scale_engine/) |
| 2005 官方 2+4 GHz | research/delegated/a2_literature/data/2005_iop_21_6_S09 的官方 EXP 与 Part 1 的 fresnel_restore | [官方试验说明](https://doi.org/10.1088/0266-5611/21/6/S09) · [冻结校准程序](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part1_current_space/) |

公开资料包保存本轮代码、判定数据、所选材料、图及实付时间。实测原始数据与前轮体量较大的历史观测按来源和上述路径取得。公开包解到 .artifacts/operator_fixedpoint_isp_20261202/。各物体及配对条件在输入目录中映射。运行准备会重建本地 gate1/data，分别包含训练视图和独立评分数据。  [输入目录](gate1/manifest.json)

## Gate-1 顺序

以下命令先装配掩码，生成上界回执，然后做在线比较。复跑在线结果写到新目录。冻结资格门只让合格条件进入在线方法。

~~~sh
G1="$ROOT_STUDY/gate1"

"$BIN" "$G1/prepare.py"
"$BIN" "$G1/upper.py" --groups basin weak fresnel
"$BIN" "$G1/upper.py" --groups multiring --file upper_multiring.json
"$BIN" "$G1/upper_regional.py"
"$BIN" "$G1/upper_austria.py"
"$BIN" "$G1/fresnel_reference.py"
"$BIN" "$G1/upper.py" --groups fresnel --file upper_fresnel_single.json
"$BIN" "$G1/fresnel_low.py"

"$BIN" "$G1/run.py" --run-dir replay_runs \
  --upper upper.json upper_regional.json upper_austria.json upper_fresnel_single.json \
  upper_fresnel_joint.json upper_fresnel_low.json upper_multiring.json

"$BIN" "$G1/score.py" --run-dir "$G1/replay_runs" --out "$G1/replay_scoring" \
  --upper "$G1/upper.json" "$G1/upper_regional.json" "$G1/upper_austria.json" \
  "$G1/upper_fresnel_single.json" "$G1/upper_fresnel_joint.json" "$G1/upper_fresnel_low.json" \
  "$G1/upper_multiring.json"
"$BIN" "$G1/background_checks.py"
"$BIN" "$G1/astra_independent_replay.py"
"$BIN" "$G1/fresnel_detail.py"
~~~

单独补跑一个条件时，给 run.py 指定 --case 与完整 ID，并传入对应上界文件。score.py 按存档原频掩码重解。原辅助电流不会流入独立评分。成本账从封存的 runs 和 scoring 重算。

~~~sh
"$BIN" "$ROOT_STUDY/build_ledger.py"
~~~

[门槛](gate1/PREREGISTRATION_ZH.md) · [上界补查](gate1/qualification_amendment_ZH.md) · [独立评分](gate1/SCORE_METHOD_ZH.md) · [成本账](COST_LEDGER.json)
