# 虚拟照明宿主零陷的输入审计

检验用同次实验采得的训练复场 $K_{\mathrm{train}}$ 和同端口物理字典构造照明系数 $A$，能否对未知宿主减少响应并保留真弱增材 $K_+-K_h$ 的有效方向。在线只能接收一案的训练字段与公开布阵。正负观测的配对关系、材料掩码、宿主洁净复场与弱体增量只进入封存后的诊断。档案中的孔径、频率、损耗及去核均按父材料配对。

## 单频合成档案

- 根目录为 `.artifacts/host_decoupled_weak_target_20261202/single/data`。训练入口 `public/{ID}.npz`，文件名和字段 `observation_id` 一致。分离柱正例为 `strong_weak__full`、`strong_weak__half`，配对去弱柱为 `strong_weak_null__full`、`strong_weak_null__half`。闭壳正例为 `closed_shell__full`、`closed_shell__half`，配对去核为 `closed_shell_null__full`、`closed_shell_null__half`。八个视图来自两件历史开发标本。生成记录在档案的 `manifest.json`、父研究 `research/tm_scattering_pathology_20261202/data/manifest.json`、以及 `research/host_decoupled_weak_target_20261202/data_replay.py`。
- 文件均按接收行、发射列存储。满环训练是全矩形 $32\times16$，端口索引 `[0:32,0:16]`。半环训练是全矩形 $16\times8$，索引 `[0:16,0:8]`。`tx_angles`、`rx_xy`、`k`、`width` 及 `n` 可直接传给 32² 原频圆盘脉冲算子。域宽 3.2λ，$k=2\pi$，接收半径 3λ，入射为平面波。独立 96² 方脉冲算子产生洁净场，原频反演是 32² 跨格。正例的强柱／弱柱 χ 为 5.0／0.4，闭壳壁／弱核为 4.5／0.6。 [父材料与阵列](../../../research/tm_scattering_pathology_20261202/specimens.py)
- 父观测以 `np.random.default_rng(2026120200 + i)` 产生 proper 复高斯噪声，每件一份 $32\times16$ 标准化噪声。每个视图的复 RMS 尺度是该正例训练块洁净场 RMS 的 10%，实、虚各 $\sigma/\sqrt{2}$。满／半环重叠口共噪声方向，绝对尺度按视图变化。同视图正负用同一绝对噪声，重算差范数至多 $2.2\times10^{-16}$。分离满／半 $\sigma=0.0483806824/0.0219174762$，闭壳满／半 $\sigma=0.0417875841/0.0189156523$。 [噪声与采集实现](../../../research/tm_scattering_pathology_20261202/generate.py)
- 离线 `private/{strong_weak,closed_shell}.npz` 中 `Y_clean`、`Y_null` 均是 $48\times24$ 洁净物理矩阵，另有粗格 `Y_coarse`、`Y_null_coarse`，以及 `U_true`、`J_true`、`chi_true` 和各分区。两份 `private/*_null.npz` 重解去弱材料，保存该材料的 `U_true`、`J_true`。其 `Y_clean` 与正例的 `Y_null` 逐元素相等。正例拆分 $Y_+-Y_h=Y_{\mathrm{weak}}+Y_{\mathrm{host\ delta}}$ 的数组误差范数至多 $3.3\times10^{-14}$。`Y_strong` 是有弱体时的宿主电流贡献。`Y_null` 是真的删弱后重解。`Y_weak_alone` 是孤立弱体响应。三者对应不同物理情形。以 $\sigma\sqrt{N}$ 为归一化，原端口弱增量范数依次是分离满／半 1.182／3.573、闭壳满／半 1.945／3.863。 [配对生成](../../../research/host_decoupled_weak_target_20261202/data_replay.py)
- 原评分用偏移的 16 接收 × 8 源块 `[32:48,16:24]`，与满、半环训练均源收双不交。半环另用对侧 `[16:32,8:16]`，该块在满环中属于训练。两种诊断分别记账。若需要单源或单收留出，完整离线矩阵也支持 `[0:32,16:24]`、`[32:48,0:16]`。半环取前 16 接收或前 8 发射。以上原归档独立探针保存洁净复场。本轮冻结的单源诊断额外使用全部 48 行与偏移源列，单收诊断用偏移接收行与对应训练源列。若报告同时列出双留出，这个扩展单源诊断和双留出有重叠，不能据此又计一个独立样本。 [原评分](../../../research/host_decoupled_weak_target_20261202/score_single.py)

## 五频闭壳派生视图

归档父文件位于 `.artifacts/multifrequency_loss_dispersion_20261202/observations`，本轮取 `ld26_closed_shell__A__h50.npz` 与 `ld26_closed_shell__B_high__h50.npz`。原轴为 $f\times r\times s=(6,24,12)$，频率 0.50、0.80、1.20、1.60、2.20、3.00 GHz。本轮冻结 0.50、0.80、1.20、2.20、3.00 GHz，即零基索引 `[0,1,2,4,5]`。保留低频起点与两端频点。A 的壁／核 χ 实部为 6.25／0.85 且无损。B_high 在相同实部、同几何上有壁／核电导 0.60／0.12 S/m，以 $+i\sigma/(2\pi f\epsilon_0)$ 进入 χ。两父文件的原始噪声数组逐元素相等。与 `__primary` 文件的同材料条件分别对应细格 5 mm 与主格 7.5 mm。 [父模型与协议](../../../research/multifrequency_loss_dispersion_20261202/design.py)

- 每频训练矩形为 18 收 × 9 源。`TRAIN_R=[0,2,3,4,6,7,8,10,11,12,14,15,16,18,19,20,22,23]`，`TRAIN_S=[0,1,3,4,5,6,8,9,11]`。补集为 `HELD_R=[1,5,9,13,17,21]` 与 `HELD_S=[2,7,10]`，三类留出逐频共 54、54、18 个复端口。接收半径 0.255 m，共 24 角。原照明 12 个等角平面波。源列幅度 `1/sqrt(72)`。切五频时保留档案幅度，入射总归一化能量为原六频的 5/6。噪声父档以四父材料无损基准的整体复端口 RMS 乘 1% 得一个共同绝对尺度 0.0007081116401402726，仍为 proper 复噪声。Gate-0 派生 10% 视图由主实验另记其按训练 RMS 标定的尺度和配对关系。 [父造数程序](../../../research/multifrequency_loss_dispersion_20261202/observe.py)
- 父文件包含 `clean`、`noise`、`observed`、`f_ghz`、`region_q`，其中真值和完整端口只用于离线阶段。A/B_high 的匹配去核由 `closed_shell_geometry.npz` 的 `frac_fine` 及 `region_q` 构造。清零第二列弱核物性，原细格 `make_waves(step=FINE_H, frequencies=...)` 同一频率与原 PML 全波重解，再乘原 `AMPLITUDE`，配对相同噪声。细格正例重放可与父 `clean` 核对。原 LD26 归档列表中没有 A/B_high 的去核文件。`.artifacts/host_decoupled_weak_target_20261202/multi/data` 的现存去核是另一个六频 Debye C 父合同。 [FDFD 正演](../../../research/multifrequency_loss_dispersion_20261202/wave.py)
- 本轮派生 ID 为 `ld26_shell_A_5f`、`ld26_shell_A_null_5f`、`ld26_shell_B_high_5f`、`ld26_shell_B_high_null_5f`。`output/online/{ID}.npz` 保存仅可用于训练的数据和盲拟合字段。`output/raw/{ID}.npz` 和 `output/raw/metadata_multiband.json` 保存完整端口、配对共噪声参数、细格复算和离线应力误差。 四份训练块均为 5×18×9，训练数组与离线矩阵的对应训练切片一致。派生复 RMS 尺度 A 为 0.007242025776，B_high 为 0.005167520403。审计逐元素核对每对共享噪声相等，观测差与洁净差的最大绝对残差小于 1.6×10⁻¹⁷。 [本轮精确重放与在线白名单](gate0_multiband.py)
- 此处只有一件闭壳几何。正负、五频、有无损和粗细网属于配对改变。物理删核必须保留壁的完整复材料，含损耗。闭壳导电性变化也改变正例核的虚部，应将这个既定差异带入解释。

## Fresnel 2005 能检验的量

官方原档在 `research/delegated/a2_literature/data/2005_iop_21_6_S09/{FoamDielIntTM,FoamTwinDielTM}.exp`。发布数据每频每个源 241 接收，源相关扇窗 60°–300°。Int 有 8 源，相隔 45°。Twin 有 18 源，相隔 20°。接收整度编号，收发半径 1.67 m。原七列按总场减空场并共轭接出射 Hankel-1。空场多极校准只使用无目标复场，训练包保存训练源固定入射系数。噪声和建模误差在真实测量中未知，合成的 proper 噪声假设无法直接套用。没有实测逐像素真值。 [原论文图 5、表 1 及 §§4–5](https://iopscience.iop.org/article/10.1088/0266-5611/21/6/S09/pdf#page=8)

现成双留出包为 `.artifacts/part2_tap_ready_20261202/fresnel/{online,offline}/{对象}/{02,04,06,08}GHz.npz`。完整 ID 为 `fresnel_2005/{对象}/tap-part2-v1/{2,4,6,8}GHz`。训练及仅留源、仅留收、双留出按无序物理边互斥，频率共享端口分折。表中矩形从全部合法训练列子集穷举。对每个非空列子集 $S$，计算 `mask[:,S].all(axis=1)`，所有为真的行与 $S$ 组成该列集最大矩形。按训练条目数最大化 $|S|\,|R|$。Int 枚举 31 项，Twin 4095 项，两个全局最大均唯一。

| 历史实物配置 | 训练有效条目／打包形状 | 源／收／双留出条目 | 含全部训练源的共同接收行数 | 最大合法训练矩形与原始一基源号 |
| --- | --- | --- | --- | --- |
| `FoamDielIntTM` | 948／284×5 | 573／240／147 | 0 | 155 收 × 2 源，5、6（180°、225°） |
| `FoamTwinDielTM` | 2214／280×12 | 1128／576／303 | 0 | 126 收 × 4 源，14、15、17、18（260°、280°、320°、340°） |

Int 若需至少三源，最佳为 85 收 × 3 源（5、6、8），对双空间正交和随机 $A$ 的可选维数仍很少。测量矩阵缺失处的零只作存储占位。用 $K_{\mathrm{train}}A$ 时，每个非零权重所对应测量必须对该输出的接收行真实存在。限制到合法矩形最直接。若规定按输出变支持，需要按每输出记录支撑及诱导噪声协方差，并重新冻结对照。相同矩形上的幺正变换不改变有正确白化的全观测信息。尺寸截断后 $A^*\Sigma A$ 决定噪声与有效维数。双留出评分始终用原始未混合物理源收。 [Fresnel 冻结协议与原始边登记](references/part2_fresnel_protocol.md)

Fresnel 2005 本地完整补件的四个公开构型全部包含泡沫和第二种材料。原作者在 §5 提到单独做过纯泡沫介电常数校准，表 1 与补件没有提供其复场。空场只是移除整个标本的背景参照。Fresnel 2001 的 `dielTM_dec{4,8}f.exp` 为直径 30 mm、偏轴约 30 mm 的单介质柱，收发半径约 0.76／0.72 m。与 2005 内塑料柱直径 31 mm、纵向偏心 5 mm 或外柱中心间距 55.5 mm，以及 1.67 m 收发和独立校准均不匹配。没有可确认的同配置纯塑料或纯泡沫负控。 [2005 原始协议](https://doi.org/10.1088/0266-5611/21/6/S09) · [2001 原始构型](https://www.fresnel.fr/perso/belkebir/Articles/Ip01Introduction_Belkebir.pdf) · [2001 实验设备](https://www.uni-kassel.de/fb16/tet/marklein/paper/paper_ip2001_marklein_balasubramanian_qing_langenberg.pdf#page=2)

只有把**外置**塑料柱定义为干预时，图 5 中的 Int 在标称几何上才相当于 Twin 去外柱，二者都保留内柱。两个原档共同采得的物理发射角仅 0°、180°，每角 241 个共同接收角，但 Part 2 的训练源交集为空。取共同原始训练视图需另冻结并复核物理边泄漏。原档两配置的同角空场差值范数相对于 Twin 空场在 2／4／6／8 GHz 分别为 0.90%／2.26%／3.26%／4.14%。离线最佳复标量拟合后仍为 0.15%／0.27%／0.15%／0.22%，仅是空场校准差诊断。跨配置的相减仍包含布置和模型误差，仅能作为外部加柱的回顾性探针，对内弱核去除和真正匹配的宿主零陷没有直接验证力。

另有 Cayley 的 `.artifacts/operator_fixedpoint_isp_20261202/gate1/data/{online,offline}/fresnel_2005_{FoamDielIntTM,FoamTwinDielTM}__joint_2_4GHz_r01--{2,4}.npz`，为 32² 共享材料图入口。其另冻稀疏掩码也没有全训练源共同接收行。同法得到 Int 174×2、Twin 141×4 的最大训练矩形。两物体该版本训练源角交集只有 0°。Cayley 与 Part 2 掩码不同，跨合同端口不能用于补矩阵空项。 [Cayley 低频合同](../../operator_fixedpoint_isp_20261202/gate1/FRESNEL_LOW_BAND_CONTRACT_ZH.md)

## 条件 Gate-1 可复用基线

- **同一单频合成合同。** `research/tm_scattering_pathology_20261202/baselines.py::run_method` 提供 `born`、`tsom`、`csi`、`cie_hard`、`cie_soft`、`dbim`。`research/host_decoupled_weak_target_20261202/run_single.py` 可对上述同文件跑经典对照和联合 GN／宿主投影／宿主不投影。既有同 CPU 逐例表 `results/single_scores.csv` 中，分离满半环端口预测最强为 DBIM（独立探针 .1894／.5726），弱突出度最贴真的是 CSI／Hard-CIE。闭壳满环 Soft-CIE 有最低独立探针误差 .2996、Hard-CIE 弱突出度误差最低 .2401 但独立探针 .9461。闭壳半环各臂独立探针误差均大于 1.44。这些数值是历史暴露证据。若进入下一门，应冻结一套与方法指标相符的共有计费和选步合同。同数据和算子允许做纯 $A$ 的增量对照。 [单频逐案结果](../../../research/host_decoupled_weak_target_20261202/results/single_scores.csv)
- **同一有损材料合同。** `research/multifrequency_loss_dispersion_20261202/invert.py` 的原频投影 DBIM 有无色散、顺频、跳频和联合路径。对 A/B_high 共享导电式 `nondisp` 的两参数盒直接对应父物性。按新频轴与新噪声生成共同训练输入，并按真实原频复场验收。此前 `host_decoupled_weak_target_20261202/multifrequency.py` 的交替及联合对照使用共享 Debye 三参数谱，原观测为 C，适合移植机制，既有数值不是 A/B_high 的同条件成绩。
- **同一实测端口合同。** Part 2 的 `fresnel/run_fresnel.py::band_inputs` 及 `engine/tap_dbim.py::run_bands` 已实现原始圆盘核、逐频投影 DBIM 与 `support9/full9/full5/fft/dense` 后端，可用 `fresnel/score_fresnel.py` 对独立端口原频重解。Cayley 2+4 r01 较窄的共同网格上，`gate1/run.py::dbim_tv` 以及 `inherited_cie` 是同合同直接对照。原报告中 Twin／Int 的三折预测为 .0593／.0551／.0605 及 .0709／.0393／.0655。矩形限制会改变观测，需同样限制所有比较臂并重跑。 [Cayley 实测报告](../../operator_fixedpoint_isp_20261202/GATE0_GATE1_REPORT_ZH.md)

本审计按原数组检查形状、共噪声、分区增量恒等式、训练掩码、源角交集和空场差。Gate-0 的合成配对可直接落实信息边界。现有 Fresnel 双留出支持真实复场预测迁移，缺少可配对的纯宿主弱芯阴性证据。
