# 三维合成反演复算

从 Inv_SLAM 根目录运行，或将代码与数据恢复到相同相对位置。脚本使用 Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。CPU 为 Apple M4，运算全程设置单线程 BLAS，完整计时包含共享主机上的争用。原 12 秒墙钟的结果以保存数组为准。相同代码重跑时，机器负载会改变截止之前到达的步骤。

依赖的母源码包括以下文件。母物理实现从自己的相对路径定位离散核，需保持目录层级。

- research/port_maxwell_highres_3d_benchmark_20261211 下的 physics.py、contract.py、stages.py、reconstruct.py、score.py。
- research/port_maxwell_parasitic_ceiling_break_20261209 下的 design.py 与 network.py。
- research/port_maxwell_gpu_fresnel_20261207/refine 下的 kernel3.py 与 cie3d.py。

## 从保存预测重算

依次读取 synthetic/runs 中逐臂原墙钟轨迹、predictions 中的封存材料与复波、replay 中 5 秒 CPU 及四步轨迹、cpu5 与 step4 中的预测。各输入包含完整复数 H1、H2。封存程序先核对预算、候选、预测和原物理残差，再由离线入口打开 acquisition/vault 中的细格材料与波。计时文件已有的封存标记可原样使用。

```sh
S=research/pm_ext_p2_fixedpoint_spectral_20261212/synthetic
R=.artifacts/pm_ext_p2_fixedpoint_spectral_20261212
O="$R/recalculated"
P=Gaussian/.venv_nn/bin/python
"$P" "$S/verify_reference.py"
"$P" "$S/restricted.py" --root "$R"
"$P" "$S/invert.py" --root "$R" --mode seal
"$P" "$S/cpu_replay.py" --root "$R" --seal
"$P" "$S/evaluate.py" --root "$R" --output "$O"
"$P" "$S/tables.py" --output "$O"
"$P" "$S/plot.py" --root "$R" --output "$O"
```

如使用已安装同类依赖的环境，可把 P 设置为对应的 Python 可执行文件。两项恒等式检查输出到脚本目录，逐次结果为 checks.json 和 restricted.json。其余评估与图件写入 O。材料和留出评价直接使用母 score.py，另存未扣空场原波、核对原始复数及归一化训练指标。

## 用保存的训练波重做反演

先完成同级 acquisition 的细格采集，或恢复原有 acquisition 文件。为避免覆盖，复算放在新目录。训练程序仅从 legal 获取 design.npz 和八个对象各自的 coded_70 与 coded_sigma_70。需要 24³ 主数据，32³ 网格敏感性不进入材料优化。单独留出 vault 后，预测过程仍可完成。

```sh
S=research/pm_ext_p2_fixedpoint_spectral_20261212/synthetic
R=.artifacts/pm_ext_p2_fixedpoint_spectral_20261212
A=.artifacts/pm_ext_p2_new_replay
P=Gaussian/.venv_nn/bin/python
mkdir -p "$A/acquisition"
cp -R "$R/acquisition/legal" "$A/acquisition/"
"$P" "$S/invert.py" --root "$A" --workers 2
"$P" "$S/cpu_replay.py" --root "$A" --workers 2 --main-first
"$P" "$S/invert.py" --root "$A" --mode seal
"$P" "$S/cpu_replay.py" --root "$A" --seal
cp -R "$R/acquisition/vault" "$A/acquisition/"
"$P" "$S/evaluate.py" --root "$A" --output "$A/scored"
"$P" "$S/tables.py" --output "$A/scored"
"$P" "$S/plot.py" --root "$A" --output "$A/scored"
```

原轮为尽早运行，先对原六体启动墙钟，再在高对比数据生成后单独对两件变体启动相同路径。最先两件 four_cubes、eccentric_core_shell 的辅助臂第 4 步预测调用 work_match.py 的旧入口，后改由 cpu_replay.py 同时覆盖全五臂的等 CPU 与第 4 步。旧入口作为费用追溯保留。它产生的 8 个已验证第 4 步预测在补充运行中逐一核对并复用。全部新预测统一调用同一个母 estimate 函数。已存在的有效文件会被跳过，需从头比较时请使用另一空目录。

## 数据字段

- scores.csv 对应主 12 秒墙钟。selected 和 selected_wall 表示训练目标选定步与完成时间，seconds 为实际整臂秒数，overrun 是越界部分，eligible_updates 为按时完成的非初值审核数。steps 是保存的最后提案编号。common_cpu_rel 表示将同一对象五臂按最小实际 CPU 时间再截断的训练最优点材料误差，仍受 12 秒墙钟期限限制。
- cpu5.csv 与 step4.csv 分别对应 5 秒进程 CPU 时间择优和第 4 次原样材料提案。replay/ 中的实际成本包含补齐第 4 步的费用，超出 5 秒进程 CPU 时间的操作只供等步诊断。若 CPU 或第 4 步的材料与已预测者完全相同，reuse 指出复用位置，预测增量成本记零。同一重放账本的费用在表间不可重复相加。
- trajectory.csv 和 cpu_trajectory.csv 保存逐次材料误差、IoU、状态代价或残差、原波审核及其实际时间。in_time 指提案完成，audit_eligible 才指原物理复核可用。CIE 轨迹继承母实现的阶段编号，0 代表第一阶段。network.csv 的各个频率是配对条件。comparisons.csv 存加载减基线的逐项差，负误差差值与正 IoU 差值表示改善。
- scores、cpu5、step4 的 h1_contrast_relative 与 h2_contrast_relative 使用空场扣除后的观测范数为分母。h1_relative 与 h2_relative 以全波范数为分母。纯内部误差、背景 RMS、全部七档 IoU 与对应体积比同表。逐臂轨迹原数组为 runs/{target}_{method}.npz 的 trajectory 及 replay/{target}_{method}.npz 的同名数组，形状为步数加一乘 1728，按 C 顺序还原成 12³。
