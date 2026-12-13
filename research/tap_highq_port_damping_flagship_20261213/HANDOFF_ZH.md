# 全波 PEC 反演复算与研究交接

[研究报告](REPORT_ZH.md) · [定理](THEORY_ZH.md) · [交互图册](viewer.html) · [预定规则](FORMAL_ZH.md) · [事后反证](FOLLOWUP_ZH.md) · [数据与复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tap-highq-port-damping-20261213)

## 1　怎样复核一次结论

下载 Release 中的 `pillar3-pec-fullwave.zip`，在**空目录**解压。它包含 `research/tap_highq_port_damping_flagship_20261213/` 内的程序、文本、图和派生表，以及相同名称的 `.artifacts/` 子目录，后者保存合成观测、盲波、逐次材料、计时和审计记录。不要用 GitHub 自动生成的源码压缩包代替数据包。所有命令在含 `research/` 的根目录执行。

~~~
D=research/tap_highq_port_damping_flagship_20261213
python -m pip install numpy scipy matplotlib Markdown
bash "$D/pipeline.sh" tables
~~~

以上只读取已存结果并重建统计、矢量图、图册和网页。需要对时间与盲测选点作独立复核时，另用已安装 PyTorch 的 GPU 环境执行以下各项。单机按顺序运行。对于相同算法，运算库差异和壁钟的微小移动会改变迭代末点，留存原始输出可避免混同不同批次。

~~~
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B "$D/audit.py" primary
python -B "$D/audit.py" hardware
python -B "$D/audit.py" ablation
python -B "$D/audit.py" reverse
python -B "$D/audit.py" phase
python -B "$D/replay.py"
python -B "$D/summarize.py"
~~~

复评只在数据包副本中运行。审计以每个 `clock[:,2]` 的原始时标截取合法前缀，再从未做互易平均的 `raw` 逐件取首次最小值，和保存的 `idx`、`x` 比较。随后重算原方程和未见波。`replay.py` 对主组最终 96 个固定解另用开路电流直接解和最后匹配的次序复核。零对比度的极化电流右端为零，必须确认电流和残差同时严格为零。最初独立读出脚本直接除零而中断，修正这个检查后从头复算，预测、盲测门和原始反演均未改变。

## 2　全部从头运行

从源码目录开始，使用新的项目副本，保留 `research/` 的相对路径，起始时不带同名 `.artifacts/`。已有采集与预测文件会被跳过，切勿把在已封存目录上重画图称为独立重跑。GPU 运行环境为 Colab Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、PyTorch 2.14.1+cu130。按设备配置可用的 PyTorch 构建。CUDA 用 cuSOLVER，关 TF32。图表使用 Matplotlib 和 Python-Markdown。

~~~
D=research/tap_highq_port_damping_flagship_20261213
bash "$D/pipeline.sh" primary
bash "$D/pipeline.sh" phase
bash "$D/pipeline.sh" cpu
bash "$D/pipeline.sh" dev
bash "$D/pipeline.sh" tables
~~~

- `primary` 对应 NVIDIA L4，含所有基线、四口、同日程消融和独立读出。`reverse` 是已经看过主组后追加的频序检验，重跑顺序也放在主组之后。`phase` 对应 Tesla T4，生成四种形状的相图。两条线的设备耗时独立报告。
- `cpu` 对应 Colab CPU，含 12³ 复评真值和两件 20³ 复评真值。后者使用两个单线程工作进程，耗时较长。`dev` 在 `cpu` 写出 `explore` 后运行，对应开发组的 GPU 试验。原有开发阶段先于主组，只有复算时可调换不共享输出的作业。分机器时按原目录合并相同任务名下的独立子目录再制表。请保留一份原始数据用于比较。
- 原始采集与反演各自使用不同进程。程序通过接口分隔数据，未设置操作系统级文件访问沙箱。合成几何与种子在公开包内，公开后任何新变体在这批对象上的调参均属已曝光探索。
- `dev0` 中 CIE/CSI 用留存的 `tg_current_d0.py` 混合精度，后续批量实现对非四步边界的阶段末点逐样本处理。主组与相图均用修正后的双精度电流。正式 LM 内场采用复单精度分块消元、复双精度残差校正和逐源核验。导数自检为 `python "$D/fast.py"`，电流程序对照为 `python "$D/tg_current.py" --cavity`。整数证明用 `python "$D/witness/no_load.py"`，引用 P2 已归档材料矩，直接运行无需重建旧实验。小矩阵谱与首模分解在 `mechanism.py`，不参与选解。
- 论文图均为本轮数组绘制的 SVG 与 PDF。三维图画分片常数材料集合的实际外露格元面，不以平滑等值面补空腔或增加分辨率。网页图册对体素数值仅作显示舍入，评估读取浮点原数组。

## 3　数据字典

[完整观测登记](observations.csv) 的数据族为 `p3pec13_fullwave_20261213`。例如 `p3pec13_primary_b01_r02_F16` 是第 7 件的全口训练，`p3pec13_primary_i7_q300_e9_H1`、`p3pec13_primary_i7_q300_e9_H2` 是对应清洁留出。实物编号按物体计数，与核的矩阵行号无关。生成者为 Inv_SLAM 项目 Astra 与 Sol，数值样本均为本轮新建。[几何和曝光](OBJECTS_ZH.md) · [训练批次表](evidence/primary_index.csv) · [相图批次表](evidence/phase_index.csv)

|目录|含义|
|---|---|
|`obs_primary`、`obs_phase`|在线输入仅 `S,f,q,snr`。每行是一个拟合任务，最后两轴为接收与发射。时隙表由 `contract.py` 给出，Join 重用 A20。|
|`primary`、`phase`|离线真值 `x`、频率 `f`（GHz）、含物体与空腔端口矩阵 `T,T0`。形状为 7×18×16，前 16 行按 `field.cal` 读出，末两行乘 GAIN。|
|`repeat`、`fine20`|12³ 全体重采及 20³ 第 7、9 件。两种参考均未重拟合。|
|`fit_primary/fit_hardware/fit_ablation/fit_reverse/fit_phase`|五个并列目录。每个 NPZ 含所有已审计候选 `states`、逐试探 `clock`（阶段、步、已同步秒）、`error`、原始和逐频残差、入选索引与最终估计。JSON 给出机器、公共核、显存和落盘费。|
|`grade_*`、`replay`|分组逐件表，主组另有时间前缀、方向、等审核次数和独立复算端口矩阵。|
|`physical`、`flip`、`explore`、`meshdev`、`devcheck`、`dev0/1/1b/2`、`below`|谱诊断、曝光开发组、不同求积与低频反证。`devcheck` 额外对同开发几何采四档材料用于调试采集器，未加入相图。|
|`run_logs`|合成采集和运算日志的设备、时间、阶段与结束记录。没有运行时访问令牌、会话地址或个人配置。|

主表 `fine_rel` 是未投影体积对比度相对误差，`fine_iou` 是体积交并比，`fine_inside` 是真目标区内相对误差，`fine_background` 为区外估计对比度的 RMS，`fine_volume` 为估计体积除真实体积。`rel,iou` 使用对比度投影作诊断。`H1,H2` 是未见扣空场误差。后缀 `_noisy` 为同信噪比独立留出噪声，`_total` 改用含直达分量的总响应幅值作分母。`passed`、`waves`、`projected` 分别指主联合门、仅双波门及投影诊断门。`chosen` 从零起算，`stage,step` 为该物体入选的公共回调编号。CIE-I 批中不同物体可能提前结束，以 `stop` 的分段记录为准。

## 4　后续研究边界

保留主组和相图的所有估计。下一轮可检验用可测端口曲率选择起始频率或有效阻尼是否胜过简单高到低顺序。需先冻结规则，再换独立对象、馈电模型与损耗规律。第 9 件的跨网格变化使全波细化和材料边界误差比新增优化器更值得优先检验。重复使用当前样本不能再称独立确认。

