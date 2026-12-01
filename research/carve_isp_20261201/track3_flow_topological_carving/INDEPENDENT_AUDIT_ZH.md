# 第三线独立核验回执

独立复算直接读取在线合同、预测数组和费用账。端口残差的独立实现以 SciPy 线性卷积传播复电流，按逐源 mask 重做接收场。非零支撑足够小时，盲端口独立构造并直接求解稠密系统。较大支撑可复用上游稀疏预条件求解，另行用独立卷积检查其逐源原方程残差。

## 公式与当前空间

- 11² 四发的制造验证使用 27 条、逐发不相同的合法复场通道。独立从 Bessel/Hankel 公式逐像元算完整 Green 矩阵，再用稠密 LU 解全网方程。两个非均匀材料背景、五类编辑共十组，覆盖多孔、补料、跨活动支撑、上下盒截断与零步。有限重分析的电流和预测复场最大相对差分别为 `5.66e-14`、`5.25e-14`。原目标最大差 `2.11e-15`，回填电流全物理逐源残差最高 `4.34e-15`。比较的 Born 目标最大偏差为 `0.02921`。这份回执只检验固定有限编辑的数值还原。
- 同两背景的独立中心差分切向最佳相对差分别为 `5.95e-10`、`1.15e-9`。复端口实方向的伴随双性绝对差至多 `2.78e-17`。错电流、人为奇异局部核、耗尽预算三个拒绝情形通过。见 [有限编辑及导数数组](audit_edit_dictionary.json)。
- 在同一造例以稠密正演差分核对 38 个实幅值内部驻点，数据项斜率绝对值最大 `1.73e-10`。沿复场差构造实现最坏观测球扰动，实算目标差与裕量公式偏差 `2.49e-16`。 [两轮精炼公式核验](audit_edit_dictionary.json)
- 同一公开材料域中按逐源训练 mask 构造可见基。Hard 的变动电流在可见基上投影的最大绝对值为 `4.96e-15`。Soft 显式加回同一可见方向，复内积伴随校验最大绝对差 `3.18e-14`。对 Hard、Soft、NIE 的三步 PR+ 逐发独立复算，批量和单发的状态、梯度、方向及线长最大绝对差为 `1.14e-13`。SOM 固定相同可见基、保留整个正交补。该臂自由度与 Fourier 臂不同。见 [电流空间核验](audit_controls_track3.json)。
- 6λ 公共大观测只抽四个真实发射列，对 64² 和 96² 公开圆域制造非均匀材料，活动格分别为 3,179 和 7,126。原前向、切向、伴随最坏逐源残差在两档均低于 `1.36e-9`，端口双性相对差低于 `4.61e-9`。64、96 两档分别支付 1.189、2.778 CPU 秒，墙钟 3.689、8.790 秒。此为同 Mac CPU 稀疏 Helmholtz9 的工程验证，发射数和材料只覆盖上述诊断。见 [64²](audit_large_64.json) · [96²](audit_large_96.json)。

## 端点重放与零泄漏

- 八个历史在线入口的 Python `open` 回执只出现许可历史观测或算子。另用相同的实际 worker 在监测进程内跑完 fresh smoke 的 D 和五个对照。仅读取 smoke 的两个公开物理 NPZ，未见越权读。多数正式反演用单线程 spawn worker，此处以同进程方式复走该 worker 以保留 Python 审计钩子。回执覆盖这些实际 Python 文件打开，系统调用或其他正式 worker 的物理 I/O 未由此诊断观测。四个辅助臂的可见基 SHA-256 一致。见 [历史入口 IO](audit_online_history_inputs.json) · [实际 worker IO](audit_online_smoke.json)。
- Smoke 的六个端点、初筛小／中网格的 84 个端点，以及第二轮精炼的 21 个端点，均独立复算选择规则、实材料盒、保留的训练复场与原状态。最坏逐源残差分别为 `1.60e-15`、`1.32e-9`、`3.86e-15`。保留的全部 incumbent 序列按原频复场加公共先验重算。误差账中仅记录的未入选候选没有全量电流，检查此类候选用的是时间与资格记录。见 [Smoke](verification/online_smoke_replay.json) · [小网格初筛](verification/screen_small_public.json) · [第二轮精炼](verification/refinement_v2_public.json)。
- 精炼的两个已曝光对象 005 和 015，在三臂的预测封存后另付六次独立留出评分。材料相对误差与主评分差至多 `4.44e-16`，留出复场分数逐行相同。留出状态最大相对残差 `2.08e-15`。独立封存校验前未打开这些评分资料。见 [六份留出复算](verification/refinement_v2_holdout_subset.json)。

本回执检验数值一致性、用量和可观测的输入隔离。科学结论按材料/物体而非运行次数计数。五个对照的共同版本和原生版本差异见 [对照合同](CONTROLS_CONTRACT_ZH.md)，可移植源码版本见 [依赖来源](PORTABLE_DEPENDENCIES_ZH.md)。

在本轮目录运行。独立公式与控制检查只使用制造的公开端口；大网格检查使用公开 6λ 观测。端点重放的第一个参数指已经结束的在线运行目录。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B audit_edit_dictionary.py
python -B audit_controls_track3.py
python -B audit_large_track3.py --side 64 --budget 4
python -B audit_sealed_track3.py results/refinement_v2 --output verification/refinement_v2_public.json
python -B audit_sealed_track3.py results/refinement_v2 \
  --id va1_hold_005__full10 --id va1_hold_015__full10 \
  --public-seal verification/refinement_v2_public.json --frozen STAGE1_FROZEN_ZH.md \
  --output verification/refinement_v2_holdout_subset.json
```

正式入口的 `--guard-io` 粒度为实际工作子进程。另在已曝光 0021 上试用了该选项，结果为两个臂各自封存。进程级读账的观测和算子路径与该观测的公开 manifest 正好相符，拒绝数为零。 [子进程核验](verification/guard_smoke_public.json)

最新混合网格初筛第二次运行完成 96 条独立原频端点校验，最大逐源残差 `4.50e-15`。其中 12 条确实使用 64²，另外 84 条保留各自原网格。密／稀两个 96² 频率窗口各四臂均通过原频端点校验；匹配频率控制用相同输入窗口，另保存其端点。 [混合网格回执](verification/screen_v2_public.json) · [密频](verification/frequency_dense_96_public.json) · [稀频](verification/frequency_sparse_96_public.json) · [密频匹配对照](verification/frequency_control_dense_96_public.json) · [稀频匹配对照](verification/frequency_control_sparse_96_public.json)

正式公开核验按每面板的 `ONLINE_SEAL.json` 检查实际数组内容和 `RUN.json` 的进程读账。历史同版归档算子可由同一运行中已打开的路径复用，fresh 每件使用唯一算子和读数。正式数据计划为 258 个观测视图、7 臂、1,806 个运行。按五个面板读取已完成回执汇总，缺项保留原计划分母。运行 `python -B audit_campaign_track3.py` 获得各臂绝对原频 Φ、复场拟合、选点时刻及用到 50%、75%、90%、95% 预算时仍选同一端点的频数。 [正式独立汇总](verification/confirm_independent_summary.json)

对一个已经选出的端点和每个已付合格候选，令 \\(P_*\\)、\\(P_j\\) 为掩码后的原频预测，\\(\delta\\) 为观测附带的名义半径。保持观测能量归一化固定，球内两候选的最坏原目标差为 \\(\Phi_j-\Phi_*-\delta\|P_j-P_*\|/\|Y\|^2\\)。有存档复场时严格算差，否则用 \(\|P_j-Y\|+\|P_*-Y\|\) 上界差的范数。输出区分完整已付候选的充分证据及仅在已存 incumbent 集上的结果。该指标评估在线候选顺序对读数扰动的稳定性。

正式 fresh 面板 20 件、140 个在线端点全数通过公开复算。最大逐源原状态相对残差为 `8.94e-15`。实际子进程的 20 组物理文件打开记录逐组匹配白名单规定的两个训练档。最终端点中 43/140 在 90% CPU 前缀已可用，64/140 在 95% 已可用。名义观测球中，相对完整已付候选池，31/140 有严格正目标差下界。只和其余已存 incumbent 比较时为 43/140。 [正式 fresh 公共回执](verification/confirm_fresh_public.json)

正式在线与主评分分别封存后，独立评分仅打开预先指定的 000、005、010、015 四个离线参考。四件每臂的训练、留出发射 ID 和接收 ID 分开。重新稠密组装的 28 个原全波留出状态，最大逐源残差为 `3.42e-15`，28 个带噪和 28 个干净场相对误差均与主表逐行相同，连续材料相对 L2 误差最大差 `3.33e-16`。独立前向实际支付 5.60 CPU 秒。 [留出原回执](verification/confirm_fresh_holdout_subset.json) · [主分表差值](verification/confirm_fresh_holdout_comparison.json)

```sh
python -B audit_sealed_track3.py results/confirm_fresh \
  --output verification/confirm_fresh_public.json
python -B audit_sealed_track3.py results/confirm_fresh \
  --id carve3_new_000 --id carve3_new_005 --id carve3_new_010 --id carve3_new_015 \
  --public-seal verification/confirm_fresh_public.json --frozen STAGE2_FROZEN_ZH.md \
  --official-scores results/confirm_score_fresh/scores.csv \
  --output verification/confirm_fresh_holdout_subset.json
```

Austria 同一模板六条件的 42 个端点及六组实际工作进程的公开文件读取全部通过。逐源原状态残差最大 `5.62e-15`。封存后复算全部 42 个材料相对 L2，与主表最大差 `2.22e-16`。 [公开端点](verification/confirm_austria_public.json) · [材料分数](verification/confirm_austria_material_comparison.json)

Fresnel 16 视图的 112 个端点及 16 组实际子进程文件账全部通过。原状态逐源残差最大 `4.53e-11`。主分表和在线结果均封存后，在 2001 dielTM 2 GHz 与 2005 FoamTwin 8 GHz 两个交错布局，对 D1、D2 和 DBIM 独立稠密重算未见发射和未见接收，共 12 个留出。相对误差最大差 `4.44e-16`，逐源最坏状态残差 `2.11e-14`，实际支付 0.161 CPU 秒。 [Fresnel 公开端点](verification/confirm_fresnel_public.json) · [两个视图的真实留出](verification/confirm_fresnel_holdout_subset.json)

历史 96 个材料的 192 观测视图，共 1,344/1,344 个端点及 192 组真实工作进程文件账全部通过。180 组命中该运行已打开的同版公开算子缓存。逐源最坏原状态残差 `2.07e-14`。封存后核对 R13、R14、SRAP 三个命名家族首条半环观测的 D1、D2、DBIM，9 个材料相对 L2 最大差 `6.66e-16`，R13/R14 共 6 个真实接收补集分数逐项相同。 [历史公开端点](verification/confirm_history_public.json) · [三族样本](verification/confirm_history_holdout_subset.json)

6λ/96² 与 8λ/128² 的 24 件大尺寸观测共 168/168 个原频端点通过，24 组进程文件账也通过。逐源最坏原状态残差为 `2.80e-9`。主分表 168 行全部有原频未见源分数，无失败或缺项。固定 0000/6λ 和 0005/8λ 两件，对 D1、D2、DBIM 复算六份留出。三份重组稠密系统，另三份复用稀疏预条件求解后以独立卷积校验。材料相对误差最大差 `5.55e-16`，带噪和干净的相对场误差逐项相同，最坏留出状态残差 `1.51e-11`，实际支付 6.84 CPU 秒。 [大尺寸公开端点](verification/confirm_large_public.json) · [评分覆盖](verification/confirm_large_score_coverage.json) · [固定留出复算](verification/confirm_large_holdout_subset.json)

五面板 1,806/1,806 个正式端点及 258/258 组工作进程文件账全部通过。正式七臂账合计 9,139.86 CPU 秒，另有独立输入、封存、评分收费。共有 449 条原状态合格候选在 CPU 门之后完成，均未用于端点选择。最终选点在 90% 预算前缀已出现 700/1,806。具有名义观测半径的 1,694 个端点中，552 个相对全套已付候选有严格正稳定性下界。该计数随端口布局、候选集合和付费前缀改变。材料恢复以及独立真实端口的比较由正式科学分表和按物体聚合的统计报告给出。 [正式绝对端点与选择统计](verification/confirm_independent_summary.json)
