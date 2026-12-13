# 大阵列校准的封存复算与接口

[研究报告](ARRAYS_ZH.md) · [实验冻结](FREEZE_ZH.md) · [观测索引](OBSERVATIONS.csv) · [逐例合同](conditions.csv)

本轮在 Apple M4 的 Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1 和 Matplotlib 3.11.1 上实跑，复双精度。计算脚本均在导入数值库之前固定一个 BLAS 线程。主扫描与附加消融各用一个进程。建议在独立复算副本执行命令，保留原始计时表。

## 一键复核

项目根运行。标准归档路径是 `.artifacts/tmtt_active_calibration_flagship_20261213/arrays/`。如已单独解压，把 `TMTT_ARRAY_STORE` 指向其中含 `legal/` 子目录的绝对路径。为完整保留历史计时，首选 replay。

```sh
p=research/tmtt_active_calibration_flagship_20261213/arrays
export TMTT_ARRAY_PYTHON="$PWD/Gaussian/.venv_nn/bin/python"
export TMTT_ARRAY_STORE="$PWD/.artifacts/tmtt_active_calibration_flagship_20261213/arrays"
sh "$p/reproduce_arrays.sh" replay
```

- `replay` 读取封存端点，重算网络误差、符号检查、对照、被动替代见证、导数核对和全部矢量图。无需重新优化。重写本目录内各结果表和矢量图。
- `solve` 从 `legal/` 中的原始复波重新拟合并封存，再执行 replay。会替换指定工作区内原主预测和消融。中断可先用 `python3 -B "$p/predict_arrays.py" --resume` 续跑，随后依次单独执行 `ablate_arrays.py` 和 replay。停止或并列代表元可能随线性代数后端变化。
- `rebuild` 先执行 `prepare_arrays.py` 生成输入，继而执行 solve 与 replay。若母树在场，优先复用同名噪声和已存的 60 组 6 GHz、12 mm 原波。缺失时按原种子和源函数重建，`reused` 字段相应为零。本机单独核对这 60 组的重建差均为零。完整复算不要求额外下载旧发布包。

## 直接调用

在任务的上级 Python 路径中导入模块。输入 `loads` 为形状 $(K,n,n)$ 的复归一化并联增量，$K=5$ 或 $6$。按 OFF、$gI$、$2gI$、一个或两个对角标号、桥接态排列，端口的标号元组必须互异。`waves` 是形状一致的复散射矩阵。`target` 是 $(n,n)$ 目标 OFF 散射。`heldloads` 只给附加负载的设计值，允许 $(n,n)$、$(m,n,n)$ 或省略。入参载荷与返回的导纳均为 $50\,\Omega\cdot Y_{\rm SI}$，除以 50 才是西门子。

```python
from arrays.array_engine import fit
ans = fit(loads, waves, target, heldloads=additional_loads,
          method="bm", seed=7209, outer=3, inner=15)
delta_si = ans["delta_y"] / 50
held = ans["held_waves"]
diagnostics = ans["diagnostics"]
```

[求解器](array_engine.py) 仅读内存参数。三个配套模块 [_tmtt_bm.py](_tmtt_bm.py)、[_tmtt_native.py](_tmtt_native.py)、[_tmtt_intrinsic.py](_tmtt_intrinsic.py) 必须同目录。四个文件仅依赖 NumPy、SciPy 和标准库。`method="bm"` 是两秩球面优化加辛 GN。`native` 为母互易代数法。`dp` 为环距离至多二的图的精确离散搜索加辛 GN，小于五端口时穷举。必要时调用者在导入 NumPy 前自行限制 BLAS 线程。`fit` 不修改全局线程配置。

- `M` 是 $2n\times2n$ 并联图表。`off_y` 和 `target_y` 为 OFF 的两次逆读出。`delta_y` 是转置平均后的差分。`held_waves` 带外载首维，省略负载时首维为零。`raw_delta_y`、`raw_held_waves` 保留未做转置平均的读出。
- `signs` 是相对于本方法初始未定向列的代表元。`trace` 存连续残差轨迹。`diagnostics` 的 `elapsed_s` 与 `cpu_s` 包含在线条件诊断，`solve_s` 只到网络复波预测为止，`frame_cond` 是图表条件数，`inverse_cond` 是两次逆读出中更差的系数条件数，`defect` 是倍率约束相对残差。
- BM 与 DP 另给 `strict`、`bound_gap`、`upper`、`score`、`gn_steps`、`lsmr_iters` 等。`proof` 保存符号关联矩阵、未定向列、整数对偶与接地证书，BM 另有两组球面因子和轨迹。旧代数法不计算 SDP 证书，`strict=-1`。

## 封存层次与依赖清单

1. `legal/index.csv` 按 `group` 指向 540 个母包。各条视图仅将 `loads[iy]`、`waves[iw]`、`target[it]`、`heldloads` 和固定种子传入估计器。同一组合成观测复波可使用两种声明桥。`truth/` 只给离线评分器，存图表、真实差分、噪声及两个外测波。`conditions.csv` 记录实际上游图表索引 ib 与 it，放在代码目录，在线程序不打开。
2. [主拟合](predict_arrays.py) 在 `predictions/` 产出 540 对 NPZ 和 CSV。数组键前缀对应计时表的 prefix。每臂均保留图表、符号、差分、两种外测波与轨迹。原代数臂另存原读出，BM 臂另存全部整数证书、两秩因子和轨迹。主表封存齐全后，[离线核验](score_arrays.py) 才读真值，使用 $(A-WC)^{-1}(WD-B)$ 独立重放两次逆变换，由线性求解重放两个正向外载。
3. [同符号消融](ablate_arrays.py) 仅读合法输入和封存的 BM 方向，`ablation/` 含 540 个 NPZ 及一个计时表。保存共同初值、加性坐标端点、差分、预报波和轨迹。[配对消融评分](score_ablation.py) 使用 $Y=[(W-a)^{-1}k]^Tk-q$ 复核转置平均后的逆读出。
4. [条件汇总](summarize_arrays.py) 读主表。[无噪替代目标](alias_arrays.py) 单独读离线标签。[接口与导数核验](check_arrays.py) 包含小阵列、16 口和 64 口的无噪旧法、BM、DP 接口，以及两种连续坐标的导数与伴随。[矢量图](array_figures.py) 读取表格，复算时 Matplotlib 缓存写在工作区下的 mpl。
5. 本目录包含 [电路函数摘录](parent_rf.py)、[生成器](prepare_arrays.py) 和 [路径与存储辅助](array_paths.py)。电路来源为 Inv_SLAM 的 `run_rf_reference_planes.py`、`ws4_run_analysis.py` 与 `c_broadband_rf.py`。P3-v2 三个数值模块沿用固定倍率与证书实现，开放端口数并保留旧法符号。随包保留 [母表 90 条](parent_90.csv) 与 [P3-v2 原 600 条所需列](p3v2_600.csv)。这两份表是历史记载，新生成器不能从零推导其原计时。它们应与代码一起保留。
6. 独立分发时复制本目录以及同名 `.artifacts/.../arrays/` 内的 `legal/`、`truth/`、`predictions/`、`ablation/` 与三个日志。只想重建全部计算可保留本目录的源码、说明及两份历史表。另有母树时会自动使用 `.artifacts/port_maxwell_full_audit_remediation_20261211/rf/array_captures/n{16,64}_g6_s{00…14}.npz`、该轮 evidence 的 `c_array_endpoints.csv`、`c_array_6ghz_diagnosis.csv` 以及 `research/pm_ext_p3_v2_siegel_symplectic_flagship_20261212/calibration/{results,curvature}.csv`。
