# 3 GHz 闭腔和开放半空间复验

任务是对母论文 5.4 节的 82.3% 做逐件配对重算。理论先见上级 [证明](../THEORY_ZH.md)，之后冻结了本目录的 [合同](FREEZE_ZH.md)。所有运算都在项目根启动。父窗口使用 [highq 获得数据的脚本与复算包](../../port_maxwell_highq_parasitic_20261209/HANDOFF_ZH.md)，原奇异向量使用 [sensitivity_and_nullspace 的复算包](../../port_maxwell_sensitivity_and_nullspace_20261210/HANDOFF_ZH.md)。沿用父目录结构。归档所需路径如下。

* .artifacts/port_maxwell_highq_parasitic_20261209/{closed_modal,near}/ 中需要 contract.json、legal.npz、sealed.npz 以及 fits/p4_k20_s70_r2_l1__native__00.npz 至 __05.npz。前两项为合法输入。
* .artifacts/port_maxwell_sensitivity_and_nullspace_20261210/jacobian_nullspace/ 中需要两组几何的 __truth__switch.npz 和 __background__switch.npz。只用于封存后的离线评分。
* 原代码依赖 research/port_maxwell_parasitic_ceiling_break_20261209、port_maxwell_vector_20261206、port_maxwell_highq_parasitic_20261209、port_maxwell_vvna_strong_controls_20261210 和 port_maxwell_sensitivity_and_nullspace_20261210。脚本从当前文件位置找到项目根。使用 Python 3.13、NumPy 2.5.5、SciPy 1.18.1、threadpoolctl、Matplotlib 3.11.2。

~~~bash
D=research/pm_ext_p1_pfsom_20261212/cavity
R=.artifacts/pm_ext_p1_pfsom_20261212/cavity
mkdir -p "$D/evidence" "$D/figures" "$R"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$R/mpl"
python3 "$D/verify_operators.py"
python3 "$D/run.py" --workers 2
python3 "$D/score.py"
python3 "$D/verify_saved.py"
python3 "$D/plots.py"
~~~

若在本机运行，可把上述 python3 换成 .artifacts/z_alg_diag_python/bin/python。common.py 只读该条件的名义空场与带噪复波。current.py 实现逐码电流与共同电流两种算法。求解阶段按夹具分两个单线程工作进程，两个几何内分别按物体轮转方法次序，已写完整的 fits/*.npz 会跳过。空目录可完整重跑，在已有 fits 上重复命令会从尚未完成的物体继续。每个端点含 x、S、训练预测、回执和适用的辅助电流、全轨迹、锁的谱或无源 Fisher 因子。84 个端点完成后创建 seal.json。离线 score.py 还计算原归档 12 个参考，写入 scored/*.npz 的材料、复波、电流、投影结果，以及 spectra/*.npz 的真锚和初值导数。手工复算时从已保存的 84 个端点和 seal.json 直接运行后三行。原前向不随评分拟合。分组依据是六个物体，两个几何分别列出。

[算子检查](evidence/operator_check.json) · [逐件主表](evidence/by_object.csv) · [六件中位](evidence/summary.csv) · [同件配对](evidence/paired.csv) · [电流谱](evidence/current_ranks.csv) · [物理复验次数相同的前缀](evidence/equal_steps.csv) · [投影和复波核验](evidence/audit.json) · [独立复算](evidence/saved_replay.json) · [完整材料图册](figures/material_atlas.pdf)

## 本轮运行记录

新实验前已按上级证明和本目录合同冻结。两夹具已通过原算子等价、加载电流自洽、复伴随内积和中心差分检查。首轮两个基线的四个完整回执在 serialization.log，另两条未写出的 SOM 回执因 NumPy 布尔值不能写入 JSON 中断。已将 accepted 显式转为 Python bool，从已写出的四个文件接续，不使用未写出候选。后续 run.log 保存其余任务。总计时以逐件真实台账为准，seal.json 中 run_wall_s 只指最后一次进程启动后到封存的经过时间。

本轮已完成 84 个新端点、12 个归档参考、48 个等次数前缀，按数组复验 720 个标量。29 个求解器越时返回，保留了当时已经合格的候选，未丢弃物体。PF 降低了相对 DBIM 的闭腔弱误差占比，但同一真材分母下的弱误差增大。在两种夹具各自六件上，同一真材分母下的弱误差均增大。详见 [全部结论和反例](REPORT_ZH.md)。
