# Paper A　复算与交接

[补充报告](REPORT_ZH.md) · [双球交互图](landscape.html) · [全部三带切片](sections.html) · [实验预设](DESIGN_ZH.md) · [观测编号](observations.csv) · [源文件](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/tap_highq_port_damping_flagship_20261213/vpd_evidence) · [下载本轮复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/tap-highq-port-damping-20261213/paper-a-vpd-evidence.zip)

## 1　保留原始结果的复算路径

解压 `paper-a-vpd-evidence.zip` 后，在同时含有 `research` 和 `.artifacts` 的目录中执行。压缩包包含依赖的上层程序、历史原始输入、本次采集和新预测、物理评分与交互展示。原全波研究的其余输出另见[同一发布页](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tap-highq-port-damping-20261213)。所有原始端口波与材料为合成数据。

只看结果可以直接打开 `vpd_evidence/index.html`。双球和切片页可离线使用。公式排版使用网页端 MathJax，也附原始 Markdown。轻量复算需要 Python、NumPy、SciPy、Matplotlib 与 Python-Markdown。表格统计、双球、独立差分均无需 GPU。密集三维反演建议在云端用 PyTorch CUDA，16³ 优先 L4。实际云端环境为 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、PyTorch 2.14.1+cu130，CUDA 13.0。无需把包内所有历史程序再跑一遍。

~~~bash
d=research/tap_highq_port_damping_flagship_20261213/vpd_evidence
python -m pip install numpy scipy matplotlib Markdown
bash "$d/pipeline.sh" report
~~~

这个入口读取现有评分，重算配对数、噪声核对、费用与替代网格，并重建图、主表和网页。正文保留此次研究的判断和文中读数。换机全新运行的逐项数值应以该次生成的 CSV 为准。新工作目录保留原包，解算与评分分进程执行。

~~~bash
d=research/tap_highq_port_damping_flagship_20261213/vpd_evidence
dest="$(pwd)/replay_A"
bash "$d/pipeline.sh" workspace "$dest"
p="$dest/$d/pipeline.sh"
bash "$p" balls
bash "$p" generate
bash "$p" train
bash "$p" score
bash "$p" report
~~~

完整重跑需事先安装适合设备的 PyTorch。`workspace` 复制程序、历史输入及对照表，在新位置从空白的本轮数组开始。它拒绝覆盖已有目标位置。训练入口跳过已有预测，崩溃后可从完成的批次接续。要独立比较另一机器，另建目的目录。`bundle` 使用新文件名写入本轮数据根目录，已有同名包时拒绝覆盖。

## 2　数据、版本和信息隔离

程序目录为 `research/tap_highq_port_damping_flagship_20261213/vpd_evidence`。数据根目录为 `.artifacts/tap_highq_port_damping_flagship_20261213`。以下以 A 表示数据根、D 表示其下的 `vpd_evidence`。Astra 负责物理假设、比较和判读，Sol 参与双球、标准几何与电流基线的实现。本组原始观测由 Inv_SLAM 团队生成，归档后均属已曝光。

|内容|程序和数据|用途|
|---|---|---|
|前一轮曝光样本|`A/obs_primary`、`A/obs_phase` 及[原编号](../observations.csv)|加载同一份带噪 S。机内没有重新抽取噪声|
|三带新样本|`acquire.py`，`D/obs_bands`，`D/truth_bands`|前者输入六频训练波、频率、Q、噪声级。后者的 x、T、T0、band_ix、log 和生成参数仅用于生成与评分|
|物理候选|`compare.py`，`D/fit_组名` 的 npz 和 json|states 为所有候选，clock 三列为阶段、步号和已用秒数，raw 为原始训练波误差，idx 选出每行可用时限内最低误差，x 为入选材料|
|全波复核|`readout.py`，`D/grade_组名`|核对候选、时限、物理残差和原始训练波，重算未驱动两接收 H1 和带外 H2。前缀按截至当时已完成的原波审计选解|
|材料与损耗|`objects3.py`、`resolution_score.py`|原生格交叠积分。fine_rel、fine_iou、fine_inside、fine_background、fine_volume 依次为相对误差、IoU、内部相对误差、背景 RMS 和估计对真支撑体积比。rel、iou 是投影后诊断|
|方向判据|`local.py`，`tables/*_direction.csv`|tone 从零数，−1 代表全带。delta=0 的 VPD 即原始目标。cosine 与 mean_true 读真值，plus_mean、minus_mean 的计算不读真值|
|双球与差分|`D/balls`、`D/yee`|利用一件已知支撑检查机制。训练交互页展示前 24 步，追加 24 步另存。跨程序单一初值是事后检验|
|标准目标|`D/std` 的 obs、truth、fit8、fit12、fit16 和 audit|真值和留出波分离，先粗解再各自转入两个细网格。score 重做全波复核，tables 仅读既有复核|
|追加试验|`D/switched`、`D/smallshift`、`D/challenge` 与 `D/lower`|纯 VPD 四口、峰值敏感性、起频和电流方法、受限带双峰值。均使用已曝光的输入，无新增独立样本|

三带采集以每物体的 13 个频率合并求场，随后拆分为三套六频训练矩阵、一组公共 H2。g6、g8 用 T4 电流直接解，其余六件在 Colab CPU 用两进程、每进程单线程的 SciPy LU。运行 `acquire.py --only 6 8` 后由 `acquire.py --cpu` 补齐其余真值并生成训练包。实际首次三带反演只向训练设备传输带噪包。48 批均封存后才提供真值给读出进程。旧组与事后实验使用相同的程序隔离，不声称未知测试。脚本复现为逻辑隔离，不需要为已公开数据重新建立权限系统。

所有频带的主评分均使用清洁留出波。附带的 H1_noisy、H2_noisy 用独立噪声作敏感性诊断，重排频率后附带噪声按该行频序生成，不用它判门。T 和 T0 是匹配加载后、S 直接项之前的响应，T0 仅含空腔。分母取真值相对空腔之差的范数。H1_total 和 H2_total 保留总波尺度。首轮 12 件和三带 24 个观测的逐频互易噪声均小于所用界，最大比为 0.356 以内。[核对结果](tables/noise_bound.csv)

## 3　成本边界

同一组的时间上限等同。LM 类、子空间法和 CIE-I 的步数及停止条件分别保留。计时从读取训练数据和预处理开始，含线上选频、选增量、各次正演、更新和原波审计。公共核构建只按组及频率和 Q 各记一次。保存和终点离线评分另列。包内状态记录每次审计时刻。质量比较只用时限内的已审计候选。批时间不能再乘以物体数。下表是各项累计秒数，未折算货币。并行运行设备与批次不同，不能将其相加当成实际经过时间。

|主计算|设备|批数|上限秒/批|标定|反演|记录的离线复核|
|---|---|---:|---:|---:|---:|---:|
|12 件非电流臂|L4|27|45|1.56|234.91|24.98|
|12 件电流对照|L4|12|45|1.67|343.87|13.31|
|原相图五臂|T4|80|30|2.71|777.48|31.04|
|相图峰值 1.5|T4|32|30|2.20|314.59|12.38|
|三带八臂|L4|48|45|4.56|406.84|41.09|
|标准体 8³|L4|6|45|1.83|53.65|按件见表|
|细化 12³|L4|4|180|8.87|34.59|按件见表|
|细化 16³|L4|4|180|44.59|256.64|按件见表|
|纯 VPD 四口|T4|15|45|1.54|287.48|未独立计时|

前述九组反演合计 2710.04 秒。其后另在 L4 运行 22 批受限带对照和 8 批低增量敏感性，反演分别 210.33、57.20 秒，标定 8.67、2.67 秒，离线复核 3.38、1.36 秒，均沿用 45 秒上限。各组合计反演 2977.56 秒，未重复计入六起频所复用的主表首末两臂。无超时，CIE-I 的迭代限额和系数停止分列。16³ 细化的实测 PyTorch 峰值分配约 12685 MB。双球采集、地形和 24 步合计 196.48 秒，追加物理精修 78.48 秒，独立 Yee 方向核对 30.93 秒，标准体采集 42.01 秒。三带真值逐物体求解秒数合计 1755.19，含 CPU 多进程重叠。一次性编译、传输、队列、全局读出核初始化、部分离线分析和制图没有完整分项计时。四口旧 Split 和相图旧 DBIM 等不计入本轮反演。它们的[旧机时](../evidence/phase_timing.csv)和[切换费用](../evidence/hardware_timing.csv)在原档。

[各组合计](tables/costs.csv) · [主组](tables/primary_clock.csv) · [电流](tables/currents_clock.csv) · [相图](tables/phase_clock.csv) · [低增量](tables/smallshift_clock.csv) · [三带](tables/bands_clock.csv) · [真值](tables/acquisition.csv) · [其他测量](tables/other_time.csv) · [三带事后对照](tables/extra_clock.csv) · [受限带增量复测](tables/low_band_clock.csv)

## 4　后续复用

保留主门、曝光史、装置参数和反例。H2 很低时也必须审查材料。当前结论限于给定端口和校准模型。真实腔测量、未知损耗的联合反演和新的外部分布对象仍需要独立数据。归档保留研究证据，未包含私人对话、评议所附的论文原件或云端会话记录。
