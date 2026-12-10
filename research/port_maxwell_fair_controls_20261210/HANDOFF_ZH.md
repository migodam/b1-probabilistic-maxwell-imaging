# 公平对照交接与复算

## 找结果

|交付|内容|
|---|---|
|[审计报告](REPORT_ZH.md)|V6.2 可引用数字、同机口径、等时边界与反例。|
|[计时比较](evidence/timing_woodbury_comparison.csv)|九格的预计算、各臂壁钟、CPU 和净倍率。|
|[计时每轮](evidence/timing_runs.csv) · [逐码等价](evidence/timing_parity.csv) · [软件与硬件](evidence/timing_receipt.json)|执行顺序、每码每方法对的误差及线程证据。|
|[原逐码在线组装](evidence/timing_uncompiled_comparison.csv)|旧在线组装与预编译逐码的配对重放。|
|[等时总表](evidence/r3_equal_total_time.csv) · [逐件](evidence/r3_equal_total_time_dut.csv)|每格两种计费、三个切换开销、四个积分预算，2p 和 4p 分开。|
|[同板机制控制](evidence/r3_matched_park_control.csv) · [共同态审计](evidence/r3_shared_state_audit.csv)|在仍装第三臂的夹具中只读 A/B，排查停放支路对比较的影响。|
|[冻结合同](FREEZE_ZH.md) · [原任务](ORIGINAL_REQUEST.md) · [独立复核](INDEPENDENT_REVIEW_ZH.md)|可证伪主张、数据约束与复算范围。|

## 输入来源和归档键

- 封闭腔读高 Q 父轮的 `.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal/{contract.json,legal.npz}`。使用 `p4_code`、`z_empty_fine`、`z_empty_coarse` 和合同中的 `geometry_config`。\(K=20\) 对应夹具在项目前表的完整观测示例 `pmpc09_3d_01/closed_modal/p4_k20_s70_r2_l1`。本轮生成公开开发材料的波和切线，合同中的带噪目标波未参与计时。 [高 Q 父归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/880e98aad01e2698d3a485cbb17ecff04d4f82b7/research/port_maxwell_highq_parasitic_20261209)
- TE 和单 PEC 模型来自固定父 benchmark 的 `build`、`development_material`、`load_codes`。加载码由父脚本确定性生成，两个较短预算都取较长码序列的前缀。 [全波夹具父归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/28440e43ad6e524142e55010d47d7e24336c0419/research/port_maxwell_parasitic_ceiling_break_20261209)
- 电路配对 18 套 1× 父原波和噪声方向完整观测 ID 列于 [来源登记](evidence/input_registry.csv)。原六件来自实验 4 的分布式电路孪生，对象 ID 是 `pmhw09_n2_dut1–3` 和 `pmhw09_n4_dut1–3`。本轮按固定公式更新噪声标准差，用父在线求解与离线评分。 [Regime III 父归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/56b9f6fb304981d0544ba9d7f0e2a2c478141e60/research/port_maxwell_regime3_dispersive_closure_20261209)

本轮派生波的登记键为逐件表 `case_id`，值对应原数组文件名。算子入口为 `timing_operators.py` 中的 `naive_dense`、`naive_sparse`、`woodbury_fields` 和 `port_derivatives`，以及 `r3_equal_total_time.py` 的 `estimate`。同机基准与 Table 3 的适用口径在本轮报告登记，原研究可继续按原合同复算。

## 重新运行

项目根目录或 [Release 复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-fair-controls-20261210) 解压后的根目录均可运行。使用 Python 3.13 与 [依赖版本](requirements.txt)。计时应在同一机器中顺序采样 A 的路径，待并行电路工作完成后另开 A 的新输出目录。

```bash
pm_study=research/port_maxwell_fair_controls_20261210
pm_replay=.artifacts/port_maxwell_fair_controls_20261210/replay
mkdir -p "$pm_replay/evidence" "$pm_replay/figures" "$pm_replay/matplotlib"
python3.13 -m venv "$pm_replay/venv"
pm_python="$pm_replay/venv/bin/python"
"$pm_python" -m pip install -r "$pm_study/requirements.txt"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$pm_replay/matplotlib"

"$pm_python" -B "$pm_study/timing_run.py" --repeats 8 \
  --evidence "$pm_replay/evidence" --work "$pm_replay/timing"
"$pm_python" -B "$pm_study/timing_uncompiled.py" --repeats 8 \
  --evidence "$pm_replay/evidence" --work "$pm_replay/timing"
"$pm_python" -B "$pm_study/r3_equal_total_time.py" --mode audit \
  --output "$pm_replay/evidence" --artifacts "$pm_replay/r3"
"$pm_python" -B "$pm_study/r3_equal_total_time.py" --mode formal --workers 4 \
  --output "$pm_replay/evidence" --artifacts "$pm_replay/r3"
"$pm_python" -B "$pm_study/r3_equal_total_time.py" --mode controls --workers 4 \
  --output "$pm_replay/evidence" --artifacts "$pm_replay/r3"
"$pm_python" -B "$pm_study/figures.py" \
  --evidence "$pm_replay/evidence" --output "$pm_replay/figures"
```

A 的 `timing_outputs_<fixture>_k<K>.npz` 保存同码材料、活动口、负载、全部波与 Jacobian。重算误差以每码一项为单位，波矩阵和完整切线各自归一化。这一口径将每码局部偏差纳入验收。

B 的 `r3_equal_total_time/cases/` 每案保存一组 NPZ、逐频 CSV 与 JSON。案键编码端口数、DUT、物理拓扑及两类精确分数驻留。同一案可以对应多条计费记录，例如三臂同样的驻留跨两种计费。`--mode summary` 从已有逐件端点重做主表。暂停并行案时创建输出根下的 `PAUSE` 文件，等待已提交案退出。移走该文件后用同命令继续。原波、候选根和预测与离线真值的角色见主报告。 [主报告](REPORT_ZH.md)

## 与旧稿的衔接

历史加速表保留原比较对象。V6.2 引用本轮同列四条路径及各自因子/RHS，章节可直接使用同机表。原 Table 3 的相同每态驻留数字可作为噪声消融，采时收益应引用本轮 2／3 态或 7／8 态的等时表并标注所用口径。公共站点使用本轮独立目录。数值数组与模拟驻留没有新增实物或 VNA 观测。
