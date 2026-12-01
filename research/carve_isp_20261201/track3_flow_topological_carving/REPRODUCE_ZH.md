# Track 3 完整复现入口

从 Inv_SLAM 根目录运行。正文见 [第三线报告](REPORT_TRACK3_ZH.md)、[Astra Max 理论探索](CARVE_THEORY_DISCOVERY_ZH.md) 和 [独立核验回执](INDEPENDENT_AUDIT_ZH.md)。先看 [输入与来源登记](INPUTS_TRACK3_ZH.md)、[固定算法和评分合同](STAGE2_FROZEN_ZH.md) 及 [当前代码依赖和固定提交](PORTABLE_DEPENDENCIES_ZH.md)。下列命令沿用实际 M4 Python 3.13 环境，另一个兼容环境可把 py 指向自己的解释器。核心依赖 NumPy、SciPy、PyTorch、threadpoolctl、Matplotlib。单线程进程 CPU 为表中等预算条件，墙钟及所有超期有到账记录。

```sh
task=.artifacts/carve_isp_20261201/track3_flow_topological_carving
py=Gaussian/.venv_nn/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" -B "$task/inputs_track3.py" stage1
"$py" -B "$task/inputs_track3.py" stage2
```

## 从原始库复盘口核验

上述入口优先读便携训练档 `inputs/public`，以及留出之前锁定的 `inputs/fresh20/online`。合成的可移植评分档位于 `inputs/reference_bundle`，评分器遇到该对象切片时从该处读原真值和持出场。生成熵和直接真值长期保存在单独的 `inputs/fresh20/offline`。从 [正式 Release](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/carve-track3-20261201) 取得分离的合成训练、独立评分、上游源码、封存结果各卷。按 ZIP 内的目录展开。两份大尺寸卷要合并后再使用完整大尺寸封存清单。现有工作区缺输入时从历史登记恢复原测量，再执行 `prepare_track3_online.py`。Fresnel 原件按 [2001 作者说明](https://www.fresnel.fr/perso/belkebir/Articles/Ip01Introduction_Belkebir.pdf) 与 [2005 作者补充采集](https://beta.iopscience.iop.org/article/10.1088/0266-5611/21/6/S09/data) 取得。通过已发布的 Part 1 恢复模块和本轮入口重新得到 Track 4 的固定掩码、原标定与单独评分档。公开包提供复算入口、成绩和已反演材料。复用实测原复场沿用作者的数据取得方式。 [Track 4 原件适配](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_parallel_20261129/fresnel/)

```sh
"$py" -B "$task/check_continuum_track3.py" "$task/verification/continuum_replay.json"
"$py" -B "$task/check_mirror_track3.py" "$task/verification/mirror_replay.json"
"$py" -B "$task/audit_edit_dictionary.py" --help
"$py" -B "$task/audit_sealed_track3.py" --help
```

对取得原件的读者，下面的命令补齐公共合成包另外需要的 16 个实测训练视图和分离的持出档。脚本在工作路径恢复 22 条上游视图，从中选取冻结的 16 条。

```sh
"$py" -B "$task/rebuild_fresnel_track3.py" --raw-2001 /path/to/fresnel/2001 \
  --raw-2005 /path/to/fresnel/2005 --work "$task/results/local_fresnel_restoration"
```

## 筛选和两轮公式精炼

响应回执、预测和评分各走独立目录。公开训练文件白名单按臂实读。下列输出在新路径，可与交付原回执并列。已修正早期 Euler 半步时钟和 CPU 路径。预检失败及相应日志在本轮目录。

```sh
"$py" -B "$task/run_track3.py" --phase screen --workers 3 --small 2.5 --large 20 \
  --large-side 64 --guard-io --out "$task/results/replay_screen"
"$py" -B "$task/run_track3.py" --phase refine --workers 2 --small 2.5 --guard-io \
  --ids va1_hold_005__full10 va1_hold_006__full10 va1_hold_015__full10 va1_hold_016__full10 \
  austria_eps5p5_400MHz austria_eps7_400MHz r13_fresh_0021 --out "$task/results/replay_refine"
for mode in dense sparse; do
  "$py" -B "$task/run_track3.py" --phase frequency --mode "$mode" --large-side 96 --large 25 \
    --guard-io --methods c_frequency c_frequency_unbound c_local dbim frequency_dbim frequency_soft_cie \
    --out "$task/results/replay_frequency_$mode"
done
"$py" -B "$task/score_mixed_screen_track3.py" --run "$task/results/replay_screen" \
  --out "$task/results/replay_score_screen" --workers 2
```

## 冻结确认与重新评分

`campaign_track3.py` 验证 `STAGE2_CONFIG.json` 的文件散列，按固定时限执行五个队列，封存每份输出，然后分别启动离线评分。使用既有已封存输出时，它验证原封存。需要同代码另一次采集时，使用独立副本和新的熵。复现本轮材料必须保留发布的同一份观测和生成身份。原始时间截止受 CPU 类型调度影响，物理复算以封存数组为准。

```sh
"$py" -B "$task/campaign_track3.py" --freeze "$task/STAGE2_FROZEN_ZH.md" \
  --config "$task/STAGE2_CONFIG.json" --small-workers 3 --large-workers 2 --fresh-workers 2
"$py" -B "$task/seal_track3.py" "$task/results/confirm_fresh" --verify
"$py" -B "$task/summarize_track3.py" --target d_margin --target d_amplitude --split-cohort \
  --scores Fresh="$task/results/confirm_score_fresh/scores.csv" \
  --scores Austria="$task/results/confirm_score_austria/scores.csv" \
  --scores History="$task/results/confirm_score_history/scores.csv" \
  --scores Large="$task/results/confirm_score_large/scores.csv" \
  --scores Fresnel="$task/results/confirm_score_fresnel/scores.csv" \
  --out "$task/results/confirmation_tables"
```

点级配对、覆盖、CI 和方法绝对值见 `coverage.csv`、`paired_conditions.csv`、`paired.csv` 和 `absolute.csv`。图与真实端口见 [分析图复现](ANALYSIS_REPRODUCE_ZH.md)。每个原端点 JSON 按时间记入候选次序、稠密/FFT RHS、完整原 VIE 状态误差、真实训练误差、共同先验、失败和截止。每个匹配 NPZ 保留选点的材料、电流、复端口以及原频 incumbents。每次评分保存对应的复数未见预测。窗口中未完成的分析和对照末次动作也可根据 cost、stage、stop 重建。
