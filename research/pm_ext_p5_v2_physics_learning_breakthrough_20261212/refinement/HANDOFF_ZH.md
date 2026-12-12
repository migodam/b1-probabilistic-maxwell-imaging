# 子格学习、独立确认与强物理对照的复算入口

**一次完整开域复算有 125 个独立求解进程，每进程只读单件单档。** 这 125 条轨迹只对应旧六件、独立确认六件和超范围压力五件。正式比较每组内两档配对。全部端点首次关闭后，后续复算只能按曝光组报告。

[结果](REPORT_ZH.md) · [试验约定](STUDY_ZH.md) · [决策文件](evidence/decision.json) · [旧版输入 ID](../evidence/inputs.csv) · [新组输入 ID](../confirmation/observations.csv) · [闭腔输入 ID](../cavity_refine/inputs.csv)

## 需要的文件

沿用 [原项目 main](https://github.com/migodam/b1-probabilistic-maxwell-imaging)。从项目根目录运行，在单独的复算目录展开两份数据。第一份 [P5-v2 数值包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-physics-learning-20261212) 包含已经生成的 200 件训练、25 件开发、5 件压力、粗网权重、名义装置、原六件测量与母组对照，以及闭腔原始输入。第二份 [子格数值包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-subcells-20261212) 添加守恒网络、开发试验、独立确认组、全部开域复演预测、闭腔与实物复演派生量。代码和图表在仓库内。两包内均使用仓库相对路径。实测原始数据需遵照 [IOP 数据准备说明](../fresnel/HANDOFF_ZH.md) 获取，数值包不附第三方原始实测。

以下命令把当前目录视为仓库根。默认解释器需要 NumPy、SciPy、PyTorch、Matplotlib、Markdown，版本见[原依赖](../requirements.txt)和[逐进程记录](evidence/jobs.csv)。网络与物理都使用实数对比度 χ，空气为 0。设置单线程数，避免系统数值库过度占用 CPU。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
Z="$U/refinement"
J=".artifacts/${U##*/}"
K="$J/refinement"
```

将下载的两个数值包放在这个独立仓库副本的根目录，保留其中以点开头的 .artifacts 路径。以下解压命令跳过已存在的同名文件。应使用干净目录，避免混入历史结果。

~~~bash
unzip -n pm-p5-v2-physics-learning-20261212-replay.zip
unzip -n pm-p5-v2-subcells-20261212-replay.zip
~~~

## 先重放已封存结果

只做封存复核、评分和画图无需训练或解新的全波方程。[finish.py](finish.py) 依次执行 [close](close.py)、[grade](grade.py)、[accounts](accounts.py)、[mechanism](mechanism.py)、[tables_new](tables_new.py)、[readers](readers.py)、[charts](charts.py)。前两项的时间顺序见 [执行记录](evidence/replay.json)。后追加的按物体配对及图示由 [by_material.py](by_material.py) 和 [effect_chart.py](effect_chart.py) 读取封存后的结果，独立于求解及正式计时。手头有原归档时，复核封存不会改写首次封存时间。表格与图像会在复算目录重建。主文数字按 CSV 书写，静态网站由 Markdown 生成。

```bash
nice -n 19 python -B "$Z/finish.py"
python -B "$Z/by_material.py"
python -B "$Z/effect_chart.py"
python -B "$U/build_site.py"
```

[全部求解进程](evidence/jobs.csv) · [封存范围](evidence/seal.json) · [全部预测费用](evidence/forecasts.csv) · [入带试探](evidence/trajectory.csv) · [二次子问题](evidence/inner.csv) · [分数](evidence/scores.csv) · [配对差](evidence/paired.csv) · [压力](evidence/pressure.csv) · [体素能量](evidence/energy.csv) · [交叉重组](evidence/swap.csv) · [复波改正方向](evidence/direction.csv)

## 重新训练和开发

首次粗网网络的生成与训练串行关系见 [V2 说明](../HANDOFF_ZH.md)。用同一组 24³ 体平均标签训练第二个网络的命令和相互独立的材料检查见 [子格开发](../cell/REPORT_ZH.md)。全波开发使用相同原始体模的独立验证分流，T4 上对每族首件 80 dB 作 15 次精修，MPS 上对两件 70 dB 作 4 次精修。MPS 的第一件 80 dB 与额外 4 件 CPU 的双方法为工程检查，未进入选型投票。[五频独立确认造波](../confirmation/DESIGN_ZH.md)有单独脚本，复演优先直接使用存档的带噪观测。

验证轨迹已归档时可直接重新计算选择。若从头开发，请使用单独副本保存输出。在线分包不会上传评分器、真实几何、训练体模、旧预测或留出测量。每份在线包在其独立目录解开后，从该目录运行对应脚本。T4 是实际开发设备，也可用支持双精度的 CUDA 设备。冷启动会先按公共设计装配反投影矩阵。不要在保留旧结果的目录运行新作业，因为已完成轨迹会直接跳过。

```bash
python -B "$Z/validation.py"
python -B "$Z/choose.py"
python -B "$Z/packet.py" make dev development.zip
# 解压 development.zip 到空白的 CUDA 工作目录，在该目录执行下一行
python -B "$Z/execute.py" dev cuda 1,9,7,5,3 dev-out.zip --variants 0-scaled,1-scaled,1-fixed
# MPS 样本只使用含本地 MPS 后端和验证分流的独立项目副本
nice -n 19 python -B "$Z/develop.py" mps 2,0 1-scaled,0-scaled --fraction .265
```

GPU 的开发结果在聚合端执行 `python -B "$Z/packet.py" receive dev dev-out.zip`。从新副本重跑时，将四件 CPU 验证按相同方式分为 3,9 和 5,7，使用 0-scaled,1-scaled。验证各硬件前缀独立留存。决策比较只用五件 CUDA 与两件 MPS，不把同件的其他硬件视为新样本。新训练实验请在新的结果目录生成决策，勿覆盖本文事前记录。

## 从合法输入重算全部开域预测

[packet.py](packet.py) 从存档中导出三组包。公共设计保留预测所需的名义几何和码。新旧观测都被拆为每件每档各一个文件，字段只有 y、sigma。压力包也只提取合法字段。打包程序和在线程序分离，三个组的后端可不同，同一件同一档必须使用同一设备。不要把整个离线目录挂入在线环境。每个条件每臂从头执行，不得用已知初值或对照预测作缓存。

```bash
for g in old new stress; do python -B "$Z/packet.py" make "$g" "$g-input.zip"; done
```

在三份独立的工作目录中分别执行后端命令。输入来自上一步的相应 ZIP。主机侧 Colab 登录沿用本机用户，远端包不含身份、凭据或会话配置。

```bash
python -B "$Z/execute.py" old cuda 0,1,2,3,4,5 old-out.zip
python -B "$Z/execute.py" new cuda 0,1,2,3,4,5 new-out.zip
python -B "$Z/execute.py" stress cuda 0,1,2,3,4 stress-out.zip
```

将三份输出从远端取回至空的聚合结果副本。拷贝项目正文时保留 decision.json，新的独立执行不得沿用旧 seal.json 和 replay.json。分包接收器对已接收的同名结果不做覆盖。一次完整关账须有旧组 72、新组 48、压力 5 个成对 NPZ 和 JSON，每件都有粗格、第三次试步、第五次试步三组预测。总计 375 个保存端点。缺件会在读真值前停止。

```bash
for g in old new stress; do python -B "$Z/packet.py" receive "$g" "$g-out.zip"; done
python -B "$Z/finish.py"
```

[费用拆分](evidence/timing.csv)对同组同档六件取中位。各列中位数不必相加等于总中位，另给每项总和。计时从输入和权重读取开始，含最终双波预测。gross 含中期额外预测，dispatch 从独立进程启动至输出落盘。压力重放与普通材料一样保留完整试探。硬件、后端和数学库变化可能影响时长和浮点顺序。[摊销](evidence/amortization.csv)同时标出历史 PM 和同机 C 的平均口径。setup 为共同名义设计的一次性装配。

## 实物和闭腔

[闭腔两轮复算](../cavity_refine/METHODS_ZH.md)按同一组真实装置模型分别从边缘化均值与直接均值出发。[强起点合同](../cavity_refine/direct/FREEZE_ZH.md)在第一组评分后预定，不把 42 个端点当作 42 件独立材料。两次都在独立的 Colab CPU 上运行。由 [Fresnel 严格时钟](../fresnel_strict/FREEZE_ZH.md)规定第三个比较，三份端口求解器都必须把三频实物 TP 读出写在 210 秒以内。[实物结果和命令](../fresnel_strict/REPORT_ZH.md)。

完整数值包由 [package_new.py](package_new.py) 在本地用明确的文件列表重建。相同输入如需再次验证，只读原始数组并在新的项目副本内工作。不要将已解封的对象计作新的确认集。
