# 六件 Regime III 配对频扫的复现

本轮使用 Python 3.13、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2、scikit-rf 2.3.0。依赖按照 [父版环境](../../port_maxwell_regime3_dispersive_closure_20261209/requirements.txt) 安装。串行计算，BLAS 单线程。脚本目录相对项目根固定，工作目录任意。以下例子从项目根开始。

```sh
D=research/pm_ext_p4_noise_norm_bae_20261212/c_freq
export PYTHON=python3
export PM_FREQ_RUN="$PWD/.artifacts/pm_ext_p4_noise_norm_bae_20261212/c_freq_replay"
export PM_FREQ_SUMMARY="$PM_FREQ_RUN/results"
sh "$D/run_all.sh" full
```

若已解包本轮数组至 `.artifacts/pm_ext_p4_noise_norm_bae_20261212/c_freq/`，可用下列命令直接复算分数和图形。

```sh
D=research/pm_ext_p4_noise_norm_bae_20261212/c_freq
unset PM_FREQ_RUN PM_FREQ_SUMMARY
sh "$D/run_all.sh" score
```

## 输入与入口

- [协议](FREEZE_ZH.md)给出全部原始 ID、干预和损失。父脚本依赖同一项目的 `research/port_maxwell_full_audit_remediation_20261211/` 下 `b_regime3_run.py`、`b_regime3_freeze.json`、`evidence/b_independent_objects.csv`，`research/port_maxwell_regime3_dispersive_closure_20261209/` 下 `branch_history.py`、`branch_model.py`、`branch_study.py`，及 `research/port_maxwell_hardware_bench_20261209/` 下 `bench.py`、`calibration.py`、`circuit_twin.py`、`simulate.py`、`touchstone_io.py`。
- `generate.py` 在 `.artifacts/port_maxwell_full_audit_remediation_20261211/b_regime3/cases/<父 ID>/raw.npz` 存在时优先使用归档原波。没有归档时调用父脚本按原 RLC 网表、板、馈线和噪声种子再生。按频率配对的原始 X 真值和裸导纳只写入 `vault/`。求解器读 `in/{i}.npz` 的 `waves`，轴为七组条件、八个状态、141 频格、接收、发射。背景、真值、故障位置和噪声向量不在这个文件里。
- `front.py` 复算五锚标定、B 枚举根和每个根的 C 见证协方差。仅同锚同 B 的条件共用前端。每件的原无故障波另执行母轮逐根 GLS 和跨频拟合。只供推理的 `front/` 可由该脚本重建。`check_model.py` 执行两个端口数的导数与 IRLS 权重检查。
- `solve.py` 和 `inverse.py` 批量求解。每个文件 `pred/{i}_{j}.npz` 的 `{mode}_{method}_q` 和 `{mode}_{method}_held` 为复数裸导纳与 X1、X2、X3 未见波预测。时间字段的两个分量分别为墙钟秒与进程 CPU 秒。母程序原样保留记录到的停因。新程序状态 0 为到步数上限，1 为步长达限，2 为八次回溯未获可行下降。原子写每个文件，全部预测通过维度检查后写 `closed.json`。中断时用原输入和不变脚本重新执行尚未完成的阶段，已封存目录受保护，重新生成请选择另一空目录。
- `score.py` 在封存后按每件每格读 `vault/`，附加比对母版 CSV。若有 `matched.npz` 还会逐元素比对原母算法的导纳和 X 波预测。这些数组不进入反演。复算所需为 `pred/`、`vault/`、`closed.json`、`model_check.json` 和父 CSV。主试验逐件结果见 [paired.csv](results/paired.csv)，每件无故障、两种干预与额外噪声重复的派生 ID 由该表给出，干预位置见 [sources.csv](results/sources.csv)。
- `plot.py` 仅读汇总表及逐格曲线，生成两张 SVG 和可丢弃的 PNG 预览。设定 `PM_FREQ_SUMMARY` 时 SVG 存于结果表的上一级。仅用于本轮的临时图形缓存、预览与可再生的 `front/` 可回收。

## 后补稳定性复算

[第二份合同](STABILITY_FREEZE_ZH.md)限定后补诊断的因素与预算。`run_all.sh full` 先完成主试验的生成、封存与评分，再由 `stability.py full` 读取合法原波、原五锚缓存和已经付费的逐频 GLS 初值，执行 192 个新拟合、独立封存和评分。稳定性表的 `wall_increment`、`cpu_increment` 只计宽带阶段和留出预测，若需端到端开销还要加相应母逐频 GLS 的预处理与拟合时间。`run_all.sh score` 额外读取 `stability/` 的 24 份预测和独立 `closed.json`。两个入口均生成 [逐件稳定性](results/stability.csv) 和 [按预算汇总](results/stability_summary.csv)。

`diagnose.py` 对主试验已封存结果另作按频格的核算与配对门检验。逐格表使用相位故障下的离线位置，检查相位估计、导纳误差绝对量、权重及未污染频格是否改变。配对表列出变化方向和未做多重校正的精确双侧概率。
