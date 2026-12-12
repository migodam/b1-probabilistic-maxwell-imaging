# 三维合成复算

从 Inv_SLAM 项目根运行。正式反演采用单个 Colab NVIDIA L4，23,034 MiB，驱动 580.82.07，Python 3.13.18、PyTorch 2.14.1+cu130、NumPy 2.4.6、SciPy 1.16.3、CuPy 14.0.1。图件另用 Matplotlib、scikit-image 0.26 的 marching cubes。所有输入、封存预测和实际轨迹都在项目外置盘的同名任务目录。

~~~sh
P=pm_ext_p2_v2_highcontrast_fixedpoint_20261212
S=research/$P/synthetic
A=.artifacts/$P/synthetic
python "$S/check_release.py"
python "$S/verify_lift.py"
~~~

首条命令核验已归档的代码和预测，第二条只重做小矩阵恒等式核验。只做离线评分时，可跳到下节。完整复现包已经附有 `$A/training_only.tar.gz`。若从源码另行组包，可在新的工程副本中运行 `python "$S/link.py"` 生成。训练包附带母正演、码波、严格无源网络、原 FFT-CIE-I、9 个合法包和冻结文件。程序只取 coded_70、coded_sigma_70 和 design.npz 的合法字段。包中没有评分器或 vault。把包放到专用 GPU 目录，在**新工作目录**解包重跑，避免覆盖已有结果。

~~~sh
tar -xzf training_only.tar.gz
P=pm_ext_p2_v2_highcontrast_fixedpoint_20261212
S=research/$P/synthetic
A=.artifacts/$P/synthetic
python -u "$S/formal.py" --transfer completed
python -u "$S/cross.py" --batch cross16
python -u "$S/mechanism.py"
python -u "$S/held_audit.py"
~~~

formal.py 先组装和预热，按预置顺序依次运行八臂。每个对象完成训练和 4 个预算的预测后另存一份归档。全部完成后，`$A/formal/sealed.json` 写入每个轨迹、回执和预测的 SHA256。安全恢复可在同一工作目录重复上一条运行命令，已完成且源码哈希相同的臂会保留。重新计时请使用新的空目录。设备、冷热编译缓存、浮点库和调度都会影响实际时间，可能使时间切点更改。重新计算后的计时、清单哈希和轨迹可能与旧归档不同，原归档的 check_release.py 只用于验证原封存。

cross.py 使用已完成的三臂连续形态参数，独立运行 16³ Galerkin 网格并生成 `$A/cross16/sealed.json`。mechanism.py 读取训练锚点并生成 `$A/mechanism.csv`。其反事实步不影响任何材料选择。held_audit.py 对九件 Shape-Port 和两件开发物 DBIM-LM 用独立体素排列、双精度电流方程复算 H1、H2，不读实测标签。

## 封存后独立评分

把两组 runs、predictions、sealed.json 与 mechanism.csv、held_audit.csv 按原树形归档到完整项目的 `$A`。先核对两套封存，再进行下面的离线计算。

~~~sh
python "$S/audit_online.py"
for B in formal cross16
do
  python "$S/offline.py" "$B" 24
  python "$S/offline.py" "$B" 32
done
python "$S/summarize.py"
cp "$A/mechanism.csv" "$A/held_audit.csv" "$S/"
python "$S/plots.py" --summary --materials
~~~

审计器独立消去寄生端口、检查目标值与复核门，并对每个预算验证时限与材料选择。在两份完整清单及全部文件哈希均通过前，正式评分器不打开新增材料的标签。计时前缀与全程共 288 份主预测，外加 27 份独立 16³ 的预测。每份均有材料、H1、H2、逐列原方程残差与额外预测时间。同一臂的多个预算选中同一点时直接复用完整预测。

训练回执在 `$A/formal/runs/`，相同文件名前缀的 JSON 记录计时、阶段、状态残差、阻尼、拒步和选择序号。NPZ 中 trajectory 为按时间顺序保存的实材料，scat 为实际网络，residuals 为每个频率与每个右端的场残差。未参与当前阶段的频率槽位填零，实际参与频率数取回执 nf。FFT-CIE-I 的逐辅助步在 cie_history，只有通过原物理复核的材料进入正式轨迹。形态臂另有 params，16³ 附加实验保存同一组参数的 trajectory12。

离线评分会导入 PyTorch 的共有正演定义，CPU 版即可。按[项目依赖](../requirements.txt)安装其他数值和绘图库。新增 convergence_audit.csv 记录每个 LM 收尾分支最后 5 和 20 次实际接纳更新的相对降幅，字段 selected_here 区分最终入选分支。

## 开发历史

[历史归档哈希](dev_archive.json)对应 dev1 至 dev4。每轮同名目录中的 online.tar.gz 保留当时的专有实现。首轮错误共轭权按原样保留，另用 forecast_bundle.tar.gz 复现随后的物理预测。开发重放写入 `$A/replays/` 下的新工作目录，不会覆盖原研究封存。dev4 使用原 dev2 的形态轨迹。

~~~sh
python "$S/replay_dev.py" dev1
python "$S/replay_dev.py" dev2
python "$S/replay_dev.py" dev3
python "$S/replay_dev.py" dev4
~~~

[理论与数值细节](METHODS_ZH.md) · [正式冻结](FORMAL_FREEZE_ZH.md) · [逐材料结果](TABLES_ZH.md) · [正文](REPORT_ZH.md)
