# 基线复现与错题实证

**最需要修正的原文误读是停机量：NIE2016 与 CIE2019 都对逐源相对系数变化平方的平均值开方。CIE2019 原文的门是开方后小于 10⁻³，对应平方量小于 10⁻⁶；历史 `PAPER_CONTRACTS.json` 把它写成平方量门 10⁻³，不能再称原文规则。** 实际调用链却必须另查：R8 最终小型三维 Fourier-PR 对照固定执行 240 次更新，没有调用这个系数停机门，因而不能将它的材料误差归因于该误读。R8 二维 Foam 早期 v1/v2 的同类误用则已有明确修正，最终 v3 的阶段平方门为 10⁻⁴/10⁻⁶/10⁻⁶。

本次逐案复算还确认：R13 后续 A+ 已补齐同一批 48 对象，平均及共同实际 CPU 前缀上的材料收益确实保留；旧 U11 的 Mac/XINAN 同名结果采用不同阶段和 DPCS 秩；SRAP 主半环的全图误差改善不能等同于目标内部或拓扑恢复。下面逐条给出主张、偏差方向、修正状态和下次可执行办法。历史数组、源码和回执均未覆盖，没有新增物理实验。

## 核验方法与来源

状态分为 **已实锤错误**、**已纠正错误**、**有意适配**、**证据不足**、**实证收益**。这些状态针对具体主张，不给整个算法贴单一成败标签。源码决定程序算了什么，运行回执决定实际走了多久，封存后的材料和观测指标决定结果；报告摘要不能替代前两者。

本文的来源简称对应当前实际目录，复现时应恢复这些冻结研究目录，不能只复制同名最新脚本：

|简称|实际来源根目录（相对于 Inv_SLAM）|
|---|---|
|R8|`research/delegated/max_struct_r1/r8_worktree/research/research_max_struct_r8/`|
|R13|`research/delegated/max_struct_r1/r13_worktree/research/research_max_struct_r13/`|
|FBG-R3|`research/delegated/max_struct_r1/r9_worktree/research/research_fbg_r3_experiments/`|
|U11/SRAP|`research/srap_cie_array_study_20261121/`；历史旧主程序另保存在其 `engine_dev/hardware/`|
|P3L-R11|`Gaussian/B1/b1-p3l-r11-stable-digits/research/p3l_r11_stable_structure_digits/`|

本次只读表格复核见 [复核数值](results/baseline_record_checks.json)、[旧 U11 程序逐行差异](results/u11_frozen_runner_diff.txt)、[三维停机调用链审阅](results/three_dimensional_stop_audit.json)。`check_baseline_records.py` 从逐案 CSV 重算 R13 的 48、同 16、补 32 均值及 U11 的 11 对象胜负，不重新计算 GT 数组；007 和 24 件主半环的独立数组评分由本手册另一条复核完成，本文引用其[独立重放](results/half24_replay.json)与[逐对象配对](results/half24_pairs.csv)，未重复评分。

## E01　平方停机量与开方停机量：2019 原文误读

**主张。** 令

**q** = (1/p) Σₛ ‖Δγₛ‖₂² / ‖γₛ,old‖₂²，**δ** = √q。

NIE2016 式(15)与 CIE2019 式(16)都使用右侧开方量。2016 首阶段 δ<.01、随后 δ<.001，等价于 q<10⁻⁴、10⁻⁶；2019 §3 的 δ<.001 等价于 q<10⁻⁶。直接核对了 [NIE2016 作者全文](https://www.researchgate.net/publication/296475773_A_New_Integral_Equation_Method_to_Solve_Highly_Nonlinear_Inverse_Scattering_Problems) §III.D.4/式(15)/§IV，以及 [CIE2019 出版社原文](https://www.mdpi.com/2313-433X/5/2/27) §3/式(16)。

**潜在偏差方向。** 若计算 q 却直接用 10⁻³ 截停，相当于允许 δ≈.03162，较原 .001 宽约 31.62 倍，可能提前结束当前阶段、改变 continuation 起点与费用。它可能让基线显得偏弱或偏快；没有配对结果时，不能指定材料误差一定变好或变坏。

**修正状况：已实锤错误，历史未覆盖。** R8 `delegated/paper_baselines/PAPER_CONTRACTS.json` 的 `CIE2019.coefficient_relative_change_squared_stop=.001` 与原文冲突；FBG-R3 基线审查中将平方量 `.001` 称原文类型的表述也须收紧。本次最初仅按冻结元数据理解该条，随后直接查原文发现并更正，当前复核 JSON 已同时保存“历史字段”和“原文正确转换”，不把旧字段作为原文证据。

**实际影响范围。** 已沿 `experiments/vector_pr240_fourier.py → src/vector_pr3d.py::optimize_pr` 核查 R8 `four_cubes` 的 `CIE_sourcewise` 与 `Dual_sourcewise`：固定 `range(outer=240)`，没有计算/比较系数 δ，也没有该循环的提前退出；两份原回执均有 cycle 0–239、每阶段 120 次及 `current_PR_steps=240`。其共同 corrector 均到 300 步上限，不是收敛证书。原 CIE 历史费用为 489 LU/47,460 物理 RHS，Dual 为 488 LU/47,340 RHS，本文只引用，没有再收费为新求解。较早 exact-current 16 次与 PR 48 次也属于固定 outer 的适配。SRAP 的 `vector/invert.py` 实际计算 `.mean().sqrt()` 并与 `.001` 比较，不受此元数据错误影响。

**下次可执行办法。** 标准化保存 `statistic=q或sqrt(q)`、逐源/全局聚合、分母时点、零分母保护、有效阈值和实际 stop reason。若要声称复现论文停机，再按同一输入/物理/预算/选择规则实现逐步 δ 和正确门、封存新旧 raw 后评分。现有 R8 三维路径没有逐步 γ 差值日志，不能事后推算何时过门；它也没有被错误门截停，因此本次不凭空制造“修正阈值改善成像”的实验。

## E02　R8 Foam v1/v2 的停机误用已经修正

**主张。** R8 `FRESNEL_REPORT.md` 明确记录 v1/v2 把 NIE 原文开方门直接用于平方量；最终 `experiments/fresnel_foam_invert.py` 和 `fresnel_foam_air0_correction.py` 的 stage 配置明确采用 `1e-4 if mf==6 else 1e-6`，由 `src/fresnel_cie_fft.py` 比较实际 q。二维 `experiments/paper_benchmark.py` 也显式使用 `(.01 if first else .001)**2`。

**潜在偏差方向。** 松门的早期输出不能当成成熟基线的充分终点；混入 v3 会混淆算法、费用和停止原因。外层仍留有 `.001` 默认值时，只看顶层配置会再次误判，实际 stage 覆盖值才有效。

**修正状况：已纠正错误。** v1/v2 partial 与失败费用保留、不入最终 v3 主表；记录说明修正决定早于这些分支的留出终点评估。修正没有让所有问题消失，最终仍有 corrector 达上限和材料尖峰。

**下次可执行办法。** 将每阶段 effective threshold 写入回执，不仅保存默认值；输出旧版到新版的配置差异和排除理由，禁止删除旧成本。若复用已有 v3，不为“验证阈值”重跑同一数据。

## E03　DPCS/Fourier：同一空间不等于同一 PR 算法

**主张。** 原结构为 `J=Jd+(I−VV*)Fγ`。DPCS 由接收谱/预定秩决定，Fourier 限制的是辅助电流，不是把材料变成数字 decoder。对 `(I−VV*)F` 做正交化而继续使用未经运输的欧氏系数 PR，会保留仿射族但改变系数度量、轨迹与系数停机量。依据 FBG-R3 `src/cie_tsom_baseline.py::fourier_apcs`、R8 `src/cie_fft.py`、`STATE_AND_COST_SEMANTICS.md` 与 `VECTOR3D_REPORT.md`。

**潜在偏差方向。** 把预条件后的路径当成原生 Fourier 路径，会错误归因恢复/速度变化；把 Fourier 列数直接当独立秩，会夸大自由度。固定 DPCS 在有限孔径还可能锁住被小奇异值放大的噪声，不能仅按同一秩号比较。

**修正状况：有意适配与已披露修正。** R8 初期三维使用正交 range；最终 240-cycle 对照保留 projected IDFT 原坐标。FBG 的小 4×4 校准里两级 Fourier 实际 APCS 都只有 4 维，不能说发生了容量扩张。需要区分完整 current 的复分量、冗余系数和独立实自由度。

**下次可执行办法。** 每阶段记录 DPCS 规则及实际秩、Fourier 列数、投影后秩/未知原因、坐标度量。改变截断时让两臂共用新截断，再评价材料，不能只给候选改善表示而继续用旧基线。

## E04　逐源 PR、global PR 与双 β 不可混名

**主张。** 逐源 PR/线步按 source 列分别计算；global 只有一个 PR 系数和线步。相应停止量 `mean(||Δγ_s||²/||γ_s||²)` 与 `||ΔΓ||²/||Γ||²` 一般不同。双 β 的 current/material 更新对应不同状态度量，不是同一个标量目标的单调块下降。R8 `src/paper_cie_fft.py` 的 `sourcewise` 分支、R6 `src/benchmark_solver.py::arm_config` 和 R13 `BASELINE_AUDIT.md` 可直接核对。

**潜在偏差方向。** sourcewise→global 与材料 readout 同时变化，会把 current 耦合的收益全记给 readout；同数值门也不提供同停机语义。`global_dual` 是 global-PR Dual-CIE，`physical_globaldual` 才是另一条原物理目标路径。

**修正状况：有意适配。** R8/R13 已分列命名。R13 同 16 的 global-Dual 参考保留了 0045 仍错而 A+ 恢复的实际反例，说明该例不能仅用 global current 解释；控制仅 16 件，不能外推全 48 的独立因果比例。

**下次可执行办法。** method ID 包含 PR 耦合、βcurrent/βmaterial、坐标及重置规则；需要拆因果时只改其中一项，保持历史和共同 corrector。没有完整旧 PR 记忆时只能叫合法重启，不能称精确续接旧动力学。

## E05　PRIORS：共同 prior、可行域和训练先验分别记录

**主张。** 二维常用目标为归一化数据损失加材料 smooth/TV，R8 `src/paper_physics.py::make_model` 明确：普通 CIE 族权重各 10⁻⁴，独立 `paper_nie/paper_lsie` 为零；对应 Regularizer 是差分能量均值与平滑 TV 均值，epsilon=.01。三维另用 smooth/L2；NN 训练分布又是额外先验。仅说“同 prior”不能抹掉这些合同差异。

**潜在偏差方向。** 普通点式 modified-contrast LS 不是加空间 prior 后完整材料子问题的最小点；对 r 加 ridge 又改变了对 m 的 prior。不同数据归一化、实/复材料、box、训练初值或多频平均都会改变有效 prior 比例。低范数 Gaussian latent 也不等于所有合法 decoder 真值具有典型先验概率。

**修正状况：有意适配，须逐臂标注。** FBG/R8 带 prior 的读出采用 bounded 内层优化；A+ 的有限候选/坐标更新比较实际完整辅助损失，不能称精确全局最小。R8 独立 NIE 无额外 prior，与带 prior 六臂不是单因素方程比较。NN 保留训练/验证生成与训练费用，不能称同测量就无额外信息。

**下次可执行办法。** 回执列出 data loss 系数、prior 函数/权重/网格差分归一化、实复范围与 box、初值来源、训练分布及费用。引用原论文结果时另给“论文合同”与“共同适配合同”两列，禁止跨列直接排名。

## E06　费用与充分运行：完成、截止、收敛分别判断

**主张。** 阶段完成或 `COMPLETE` 不等于物理梯度收敛。真实 CPU、task wall、队列历时、固定投影三角解/FFT/小系统、材料内循环、审计和共同 corrector 都是费用。R13 `BASELINE_AUDIT.md`、R8 `STATE_AND_COST_SEMANTICS.md`、SRAP `COST_LEDGER.md` 给出明确边界。

**潜在偏差方向。** 只比步数/LU会漏掉昂贵辅助工作；把内层 setup 再加到外层会双计；把并发 task wall 之和称总历时会夸大等待时间；把未测启动/失败记零会低估费用。wall 截断的坏终点不是已证实的严格局部极小。

**修正状况：已披露边界。** R13 i9 主 48：CIE 46/48、Dual 48/48 完成原 3000 步，G19 仅 1/48；这支持固定 CPU 表现，不能称充分运行的性能上限。同 16 的 M4 长预算另列，不与 i9 秒数硬拼。SRAP 二维 742 条轨迹原停止为 322 schedule complete/420 wall limit；约 5.366 CPU 小时只是二维反演小计，启动、生成、评分、开发和三维另计。

**下次可执行办法。** 同对象同机配对，保存有效截止、迟到原子操作和候选资格；主费用优先取外层唯一计时，内层作为分解。给出预算性能和完整日程参考两种答案，金额、电费、未测 overhead 保留 null 与原因。

## E07　R13 的 16/48 对齐后，A+ 真收益不能再被旧结论抹掉

**主张。** 初版 A+ 只覆盖预定 every-third 16；后续补 32 并与固定 Arc 版本配对，属于已公开对象后续研究。独立从 `supplement_aplus48/analysis/stack_comparison/FACTORIAL_SCORES.csv` 重算，每法恰好 48 个唯一对象，与原 summary 一致。

|方法|同16平均 NRMSE|补32平均|全48平均|全48平均实际 CPU s|六法共同已付费 CPU 前缀平均|
|---|---:|---:|---:|---:|---:|
|CIE|.14920|.21720|.19454|106.15|.19468|
|Dual-CIE|.12786|.20584|.17985|106.26|.17978|
|G19|.15008|.17634|.16758|119.08|.18222|
|DR|.12313|.20352|.17672|84.50|.17672|
|A+-MM/R13|.10966|.17332|.15210|119.37|.15746|
|A+-Arc/R7|.10970|.17336|.15214|113.22|.15282|

**潜在偏差方向。** 拿早期 A+16 的 .10966 对其他方法全48，夸大优势；继续引用“尚无超越 CIE 证据”，又会抹掉后来同48已实测的收益。同前缀是旧 paid-candidate 的截取，不是新测得部署 wall。

**修正状况：实证收益。** 全48及同实际 CPU 前缀仍支持 A+ 在该二维合同对 CIE/Dual 的平均材料增量。原文列出的 0017/0026/0045 有结构性正例；DR/G19 仍有 A+ 没救回的对象。A+-Arc 与 MM 最终均值只差约 .000041，Arc 平均 CPU 少约 5.1%，是恢复基本保留的效率增量，非全局定理或新盲测试。

**下次可执行办法。** 固定并列对象 ID、cohort、版本、PR和预算；后续新分布确认另立封存，原48保持 exposed 标记。不能从原16移除困难对象，也不能用“每例都胜”作为承认平均收益的额外门。

## E08　A+ 同名不同版本，版本差不能解释全部排名

**主张。** R7/R8 最终读出打开 Arc candidates 和继承 gtol 保护；R13 默认为 quintic-MM/no-guard。R13 补充报告与 source/473 历史回执审查明确分列版本。

**潜在偏差方向。** 不区分版本会误称复现；反过来，仅发现选项不同就把所有排名变化归给它，也越过实证。

**修正状况：已披露、有固定对照。** 同48 MM/Arc 终点近似，主要差在早期速度和费用；该版本差不是本批最终排名变化的主要解释。还须核 cohort、采集/噪声/网格、current 初始化、PR、预算时钟、审计与选根。

**下次可执行办法。** 保存完整 options 的 effective 值，禁止“未填则默认”的跨版本迁移。先复用现有固定对照，再决定是否还缺一个会改变结论的单因素配对。

## E09　旧 U11 同名异秩、异日程：9/11 与 2/11 都有真实来源

**主张。** 对 11 个历史非暴露合成设置，旧统计参考是每例 NIE 与 Dual 材料误差的较低者。此次重新读原 CSV 逐案重算：Mac raw 9胜2平、中位降幅 30.245%，light 9胜2平、28.918%；XINAN raw 2胜9负、中位 −6.641%，light 6胜5负、+0.022%。

**潜在偏差方向。** 只按算法名拼表会把不同秩、阶段、机器、并发与截止可达性混为算法胜负；只保留旧 Mac 正例或旧 XINAN 负例都会偏。

**修正状况：同名差异已实锤。** 两份原脚本的实质 diff 已独立保存：Mac 合成 mf5/7/10 或5/8/10，β6/2/.5或8/2/.5，DPCS15；XINAN mf3/6/10/12，β3/1/.3/.1，DPCS5。Fresnel 参数相同，但并行上限4与8。原输入核验显示实测场逐元素相同、合成差为约4.79e−9尾差；不能从这些混杂条件估计纯硬件效应。原审阅 `engine_dev/HARDWARE.md` 另有同工作量耗时和当前线程记录。

**下次可执行办法。** 每个结果附实际 stage/rank/硬件/并发；用已经完成的同日程双机配对判断各机内得失，不再为了把历史胜率“修整齐”重复反演。U11 对核壳内核的正例也须保留，SRAP 只剩薄环不能称结构等价。

## E10　R8 原论文二维对象：物理合同接近与完整复现有边界

**主张。** R8 Austria 确实运行 150² 生成/32² 主反演，另有150²/64²；采用2m ROI、20平面波、40接收、3.75m半径及论文 β/mf。它比“把相似图案放进旧小算子”更接近原物理合同，但仍非作者成熟软件复现。依据 `PAPER_BENCHMARKS.md`、`PAPER_CONTRACTS.json`、`experiments/paper_benchmark.py` 及保存的64²快照。

**潜在偏差方向。** 32²误称64²、实 box+smooth/TV误称原复材料、有限 auxiliary/corrector cap误称充分优化，都会歪曲对成熟基线的判断。`relativeL2=||error||/||truth||` 与 `amplitudeNRMSE=RMSE/(eps−1)` 也不能只按 NRMSE 键名拼接。

**修正状况：有意适配。** 等面积圆盘积分 `h/√π`、固定范数10%复噪声实现、实材料、有限上限、共同物理修正器均已披露；独立 NIE/LSIE 无额外 prior另列，不能视作只有积分方程不同。150²→32²粗网真材料 residual 仍可达 .116–.301，不能将10%噪声当全部误差。

**下次可执行办法。** 分列 source fidelity、物理资格和优化充分性；先核 saved residual、阶段与 cap。要比较原生论文，恢复原尺寸/变量/正则/噪声/停止合同；若资源不允许，写清适配并报告实际恢复，不借原论文名称认证。

## E11　实测：缺失 mask、照明校准与空气可行域

**主张。** 每源真实观测是 `Ss=Ps S`，伴随必须 `S* Ps*`；缺失通道不能补成零测量。R8 `FRESNEL_REPORT.md`、`src/fresnel_adapter.py`、`src/fresnel_solver.py` 保留 source-specific 接收和空目标多极照明拟合；2001/2005 的收发合同不同。

**潜在偏差方向。** 忽略 mask 会引入虚假零约束；用目标/留出误差调照明会泄漏；把空场拟合小误差视为内部场或材料正确会过度认证。已知空气 ROI 却强制 m≥.02 还会产生背景偏差。

**修正状况：有实证修复，也有未合格部分。** 2001空场验证中位约 .025/.024，比旧柱面波 .391/.384改善；2005 Foam约 .115，不能移用2001数字。收发喇叭响应/绝对标定/噪声协方差仍未分离。固定锚点仅把box下界 .02→0，8GHz留出 .266→.136；随后原初值重跑 air0 Dual/A+ 均约 .137、材料接近、峰值仍约6.9。此为已曝光模型诊断，不能计作 A+ 新盲胜利或绝对材料精度。不同频率增加观测也不是同信息算法收益。

**下次可执行办法。** 从原始行号核相位、收发ID、训练/源留出/接收留出互斥；只用独立空目标数据做校准，预先固定合法背景范围，再封存候选。实测没有逐像素GT时报告留出复场和形态描述，不填材料NRMSE/IoU。SRAP等通道掩码的独立原始数据核对见本手册[Fresnel重放](results/fresnel_replay.json)：4338条原始行、每源241个实际接收、两种布局各733训练通道、共同1205留出源/390留出接收通道，不能把打包矩阵的空槽计作测量。

## E12　真三维不等于原规模或连续精度合格

**主张。** R8 使用真正三分量 dyadic DDA、三分量耦合和共享标量材料，是三维矢量反演；缩小到 .6λ、6³反演/8³生成不是2019的3λ、30³/60³原规模。最初 exact-current LS、正交range PR与最后原 Fourier PR又是不同算法合同。

**潜在偏差方向。** 只写“3D已跑”会掩盖电尺寸、内波长、离散和材料变量差异；一个球的 Mie误差不能认证不同网格全部图像；同 DDA 跨网格也不等于独立连续求解器。

**修正状况：有意适配/资格有限。** R8 `VECTOR3D_REPORT.md` 的四立方体8³→6³ clean mismatch约15.16%，有损层约4.46%；部分体素混合在另一个球网格的Mie误差下降不能移贴到这些成像。原3λ尝试确实进行16³/12³直接物理优化并保留截断，未完成原论文规模。复材料 A+ 未实现，不用实圆弧假冒复域。SRAP新三维的独立Mie与细网端口差属于其自身物理合同，不能反向认证 R8。

**下次可执行办法。** 分别记录真实矢量接线、独立前向参考、跨网误差、实际电尺寸、源/接收分量、全部体积指标与切片。先按模型误差限制解释材料结果，不能用更长优化掩盖不合格物理。

## E13　P3L 数字3：数值拟合通过，实际真值中横缺失

**主张。** P3L-R11 `REPORT_QUALIFICATION_UPDATE.md` 和 `DIGIT_REPRESENTABILITY_AUDIT.md` 记载：原预定占比 MSE≤.025且IoU≥.75的数值门保持PASS；实际P3 MSE .018040/IoU .9322，但中横已经丢失。本次实际查看 `figures/DECODER_3_5_VISUAL_AUDIT.png`，P3更像右括号，P5上部填充失真但仍可读。

**潜在偏差方向。** 把相对于实际 decoder truth 的小误差称为恢复清晰3，会把真值构造问题归为算法成功；反过来，本次有限拟合失败也不能证明整个 Gaussian64 decoder 数学上无法表示3。合法latent范数约48–94，不等于典型Gaussian半径约8。

**修正状况：已纠正报告资格。** `DECODER_REPRESENTABILITY_FAIL_VISUAL_THIS_FIT` 保留；原GT、测量、72份预测、数值门和费用均未换。该轮资源超限资格也未被后续报告修订抹掉。

**下次可执行办法。** 在生成测量前先评实际真值的幅值、笔画/孔/连通和语义；固定所有对象，表示失败则如实降级，不能解封后换更好看GT。区分表示族能力、有限拟合优化和逆成像三层问题。

## E14　SRAP 的内外误差与007：改善全图 L2 的具体含义

**主张。** 原研究在标准半环报告30秒 raw 21/24全图材料L2改善、light22/24；raw21胜中18例目标内部反而变差，仅3/24内外同时改善，19个胜例的高对比IoU没有提升。另一独立8材料组有内部中心恢复的真正正例，不能一并抹掉。依据 `RESEARCH_REPORT_ZH.md`、`results/spatial_balance_objects.csv` 和 `VISUAL_REVIEW_ZH.md`；本手册[独立重放](results/half24_replay.json)实际读取48份封存预测文件、评分96行，四类材料指标与历史逐行最大差均为0，复现raw21/1/2和light22/0/2及中位降幅39.085%/31.902%。这确认数字来源，不提高其材料拓扑资格。

**潜在偏差方向。** 背景伪影减少或趋近空气就能让全图L2下降；把21/24叫21件拓扑恢复会夸大。共同corrector的Φ下降也不能证明材料更好，原记录24个SRAP种子均Φ降而L2为11降13升。

**修正状况：已实锤的反例与正例并列。** 007标准半环第一步两法材料逐像素相同、约四分之一像素触20上界；SRAP后来第16步L2由11.134降到1.001，原Φ却由.446升到.639，公开minimum-Φ规则仍选第一步。Dual进入后级并选第248步。满环同对象能见核与壳，不能把半环失败泛化成方法或对象永远不可恢复；第16步也没有恢复真材料。011有相似早期饱和。这里涉及搜索可达性、预算及目标选择，不能单凭相关性宣称唯一因果或严格坏盆地。

**下次可执行办法。** 同时给全图、目标内部、背景、幅值、IoU及实际结构，所有对象同色标。若要修改选根规则，先用公开可得量冻结，再用新对象确认；不能将GT-best后验替代公开选根，也不为讲故事重跑007。

## E15　FBG-R3 E1 真值预加载：未输出也属于已访问

**主张。** 原独立评分器获准为已封存E2评分，但从旧mapping一次预加载全部12份truth，实际E2仅涉及3对象；当时E1预测未全部关闭。没有打印E1值或传给求解器不等于没有访问。依据 FBG-R3 `BLIND_PROTOCOL.md` 与 `audit/TRUTH_ACCESS_DEVIATION.md`。

**潜在偏差方向。** 把软件角色分离当作无人接触GT的严格盲测，会夸大确认资格；把同一形状的布局/噪声/起点当成新独立材料，也会夸大样本量。

**修正状况：真实协议偏差已披露。** 原E1改称受控开发/机制集；保留首次评分与成本，未重跑来修饰访问历史。评分器改为仅按已闭合batch ID建立truth读表。其后两个不同私有目录的新确认各自有冻结、预测封存和首次评分时序，未被旧预加载触及；后续正确流程也不能反向恢复E1的盲资格。

**下次可执行办法。** 在任何private读取前，校验整批预测关闭、授权及本批ID白名单；逐文件记录首次读取。对象、观测、起点、运行数分别计数。发生暴露就保留偏差、限制结论，不删除记录，也不为更好看的叙述重生成相同实验。

## 本次成本、未决项与复现

新增计算仅为保存表/源码审阅：表格复核两遍合计墙钟 **0.0803422509 s**、CPU **0.055107 s**；第二遍修正直接查原文发现的2019停机元数据误读。三维调用链/旧回执审阅另为 **0.00384945795 s**墙钟、**0.003226 s** CPU。全部为 **0新反演、0新 Maxwell LU、0新物理 RHS、0新GT数组读取**。原研究费用在正文均标为历史引用，不再加入本次新数值费用。网页访问、目录检索、文稿和工具启动未完整计时，不能把上述约0.0842秒称为全部研究劳动成本；两次宽范围检索被中止且没有科学计算。

复现上述只读检查，从完整 Inv_SLAM 根运行 `python research/experiment_handbook/check_baseline_records.py` 与 `python research/experiment_handbook/audit_3d_stop.py`。脚本不导入物理求解器；需要上述冻结目录和CSV/JSON恢复到位。若恢复目录结构不同，先显式调整来源映射，不能静默换同名版本。默认在当前目录的 `.artifacts/experiment_handbook_replay/` 生成派生审阅文件，可用 `--output` 指定本轮暂存目录，原研究文件保持只读；每次额外审阅也应保留费用。

目前会改变历史材料排名的“修正2019停机后结果”没有证据。所核R8三维固定周期未使用该门，故本次没有必要新跑；在未来实现真正论文停机之前，该资格仍须写为固定日程适配。R13全48的实际收益、U11版本差、P3视觉失格与E1暴露则已有足够保存证据，无需再做重复反演。

### 光学乘子的搜索时间与摊销

单源十六区的 91.93–158.22 秒来自论文一的两件物体联合搜索及证明。把它用作每个物体、每份观测的固定认证费用会放大神经推理的提速。权重不变时，原生几何证明和收发响应可以跨物体复用。比较提议方法时，应分别报告冷启动、几何准备、逐观测提议与求证，并只用相同物体、数据、门槛及严格结论比较速度。一组权重的证书为零只表示这组权重给不出排除证据。[同数据的独立冷启动和完整账本](../z_alg_neural_dual_pilot/index.html)

## 光学电流修正的重启对照

给 Dual-CIE 加周期修正会改变共轭梯度历史和阶段停止时刻。比较时加入同频率的单独重启，并保存从所选材料重新求得的训练与留出复场。Fresnel Twin 8 GHz 开发例中，仅重启就把未见发射误差从 26.30% 抬到 51.71%；被动对角守恒在该版本中没有一次修正获接纳。[四例诊断与对照](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/z_alg_xudong_cie/)

## 支持区剪枝的互易传递对照

支持区、材料上限和收发合同固定。在弱端口界未排除而主动区状态严格排除的 49 个已曝光配对中，39 个有一般有界传递拟合，38 个有复对称有界传递拟合。拟合使用原半径并经过区间核查；它只证明对应端口松弛可行。剩余配对中的搜索失败保持未决。 [条件、机器回执与复现](../z_alg_xudong_cie/pruning/RECIPROCITY.md)

### 光学惯性排除的三个不同上限

固定原生离散模型时，状态负惯性超过发射数会耗尽源谱。发射数超过负惯性只提供可用位置，剩下的正特征值仍需使距离超过实际半径。在 optfresh 的六件全环材料上，24 发和 32 发达到同样的 0.75 排除集合，32 发 32 收在上限 1 的最强筛选提案仅达到半径的 0.301 倍。此处的 \(2ka\approx23.7\) 描述角向带宽，32 列实际仍满秩。有限权重的距离上界不能充当某个低峰材料的可行见证。相同数据的非负 Born 模型、峰值受限的全波模型和门控后的具体反演程序需分别验收。 [阵列配对数据](../z_alg_optical_inertia/physical_revision/array/ARRAY_SCAN_ZH.md) · [Born 对照](../z_alg_optical_inertia/physical_revision/born/REPORT.md) · [反演对照](../z_alg_optical_inertia/physical_revision/inversion/RESULTS_ZH.md)

### 有损合同比较与负方向矩阵帽

**物理合同。** 固定损耗角正切时，只有活动材料 \(\chi=(1+\mathrm{i}t)x\)、\(0<x\le u\) 提供耗散比下界 \(\operatorname{Im}\chi/|\chi|^2\ge t/[(1+t^2)u]\)。真空仍允许。允许活动像素无损的合同缺少这个严格正下界，不能搬用有损椭球。18 个原生高峰读数沿用六件 optfresh 已曝光实部和几何，三个损耗角各用新的有损全波响应；四件有限网格新生成材料与这些对象分开计。[冻结材料和噪声合同](../z_alg_optical_inertia/ip_unified/numerics/loss/FREEZE.md)

**等信息比较。** 在 0.6 m 的二维 TM 例中，一件固定有损材料在 \(t=0.2,u=1\) 的接收椭球下界大于 \(1.17917r\)，同一耗散预算下所有共同非负标量乘子的上界小于 \(0.99873r\)。给相干源方向分别选乘子后，两个独立对象的严格下界均可超过半径。保留实部扇区再移位的对照额外用了扇区约束。只用一个共同参数控制部分负方向的矩阵帽，由同参数完整耗散移位支配。这个支配结论不适用于任意数据选定的多个源乘子。[同合同证据、完整移位支配证明与复算](../z_alg_optical_inertia/ip_unified/numerics/loss/REPORT_ZH.md)

**原生限制。** 原生 96² 的六个高峰材料在最紧试验上限 \(u=.75\) 时，严格接收椭球距离上端都低于 \(0.395r\)，更宽盒的接收椭球同样不能排除。此上端见证属于接收松弛。真正的低峰材料可行性由完整原生正演及其单侧误差界另判。无损的独立低峰盘只在它自己的观测球中核验，不能替代六件冻结对象。大域低上限拟合所需的负空间电流正下界对六件均成立，其前提是对应上限盒内存在符合该观测球的物理解。[原生接收区间](../z_alg_optical_inertia/ip_unified/numerics/loss/native_verified.json) · [真实电流与盘体对照](../z_alg_optical_inertia/ip_unified/numerics/feasibility/hidden_current.md) · [条件性必要下界](../z_alg_optical_inertia/ip_unified/numerics/native/required_currents.json)

### Born 终点、畸变背景及多候选排序

非负 Born 类被排除不能用于丢弃某一张图作为非线性初值。非均匀候选背景的总场应取 (I−GM)⁻¹B。扰动范数超过 1 不推出负惯性或级数发散，应分别测量实际谱半径与负方向。比较寻找一张可行图必须把已付逐点全波排序后逐盒精修到首个可行解列入对照。经证明不相容的材料盒只允许剪去确实被限制在盒内的候选。[严格实例与实际计时](../z_alg_optical_inertia/ip_guided_v4/)

## 固定本构迹与移动支撑

共同权重下全维与固定迹在 2688 盒逐项一致。用于 100/1000 盒计时的移动支撑实现还要求公共状态正定、局部更新可逆。比较正定与不定乘子时，先同样消去已知真空，正定方法应取完整正源谱。90 项差异只在已声明的 72 组权重内得到证明；冷启动凸对照在 32 个结构测试上与不定方法逐项相同。详见[原始数据与评阅回应](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/z_alg_optical_inertia/fixed_operator_paper/).


## HC-CIE-R2 的三项比较误差

- 外积曲率及其常数余核要求每个源使用同一接收算子。Fresnel 有逐源缺测，使用真实通道掩码；若要形成公共子矩阵，必须重新声明保留了哪些通道。球内的辅助电流在读成实材料后还要重解原 Maxwell，实测未见源独立评分。[源相关端口](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_r2/classical_and_measured.html)
- 差分信号的 10% 和总散射场的 10% 给出不同的分辨能力。已知参考及“只改变两处”都是公开的额外信息。对同一批对象登记两份观测版本，按改变的支撑和幅度评分，保留后者可容纳其他合法材料的反例。[两种噪声及阵列对照](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_r2/pair_results.html)
- 完整正演返回和合法候选完成入池的时刻可能不同。只存前一个时间戳时，以后一回调或任务完成时间给保守前缀，同时报告边界处无法确定的候选。成像任务的 CPU、任务墙钟、父端点历史费用和并发队列耗时分别计。[实际前缀与受影响的对象](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_r2/evidence_imaging.html)

### 16 端口材料补偿实验的比较口径

交错收发对七对由单向观测生成的歧义材料提高了约 21 倍的中位分离度。交错取得的 32 条同侧反射通道贡献了大部分差分能量。完整互易端口在相同总能量的原合同下保留交错的无噪分离能力；比较归一化距离时，须写清联合误差球、接收链数和发射次数。交换布局后要用新布局自己的数据重新找反例。一个无源额外探头的全部终端仍可能容许同一对材料。在公开制造公差内区分两频规格，与只给全场宽盒后从同一份带噪读数确定核心，是两个不同的断言。[原始材料与同数据再拟合](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_material_compensation/)

**一发一读的限定。** 对两份已知材料规格作单个相干判读时，按发射总功率和接收合路范数归一，并对量化波形重新核验整类。在 96² 的两个实际模拟记录中，放开外围材料后都找到了核心 0 与 2 的解释。单标量样品和八发矩阵样品分别登记。[同数据双解](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_material_compensation/environment/fluence_modes/reattack/DUAL_RESPONSE_ZH.html)

<!-- VA_CIE_PART1_20261201 -->
Part 1 对照确认父档案 Soft 与 Hard 同时改变了 PR 耦合和坐标度量。因果四格使用显式可见块保留原投影 Fourier 坐标和逐源 PR。原生 NIE 参考列使用文献 β 与开方门并共用本轮弱先验。原版实测和统一墙钟候选条件见本轮协议。 [Part 1 报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part1_current_space/)

### Track 3 剥膜时钟、历史清单与混网格评分

两个半步的 Euler 若只接纳首步，剥膜时间只能推进该半步。初版还沿用含外围生成种子的历史清单。修订版用字节相同的训练 NPZ 和独立白名单重新执行。混合开发面板的 64² 覆盖仅给大尺寸 6λ 观测，七条其余观测的原反演格保持其归档值。旧结果和停止成本随研究保留，主确认使用修订后合同。 [完整错误及补救记录](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/carve_isp_20261201/track3_flow_topological_carving/)

<!-- MIMO_INVFREE_CIE_20261201 -->

## 欠采样时显式逆基线的可比形式

完整 T 矩阵的线性补全定理以外部耦合满列秩为前提。r 为 16 或 24、n 为 1024 的比较保留原 K 显式求逆和去对角数据，随后用与约化基线共享的局域材料全波后端。归档点偶极试验的固定相对 K 噪声与本轮的单位发射功率波接收噪声应分别报告。 [本轮对照](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/mimo_invfree_cie_20261201/)

<!-- TM_INFORMATION_BOUNDARY_20261202 -->

## 单侧来向符号与粗网色散的量级

本轮同侧来向定义采用负指数。历史 SRAP 部分数据按正指数记传播方向。两种输入不能用同一个“半环”标签混比分辨率。连续闭壳的 6λ 核查中，普通方脉冲 72² 的特定端口差为约 30%，校正离散 144² 的全环复场差为 0.73%，窄扇区约 2.34%。处理 1% 观测时需单查模型差。 [核查实证](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_information_boundary_20261202/physics.html)


<!-- VA_CIE_PART2_20261201 -->
Part 2 中作为数值预条件的复移位与作为反演同伦的虚拟吸收按两套物理位置报告。Erlangga CSLP 多重网格原合同和本轮五点直接分解共享对照明确区分。 [原报告](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part2_large_scale_engine/)

<!-- DIR5_POWER_SWITCH_20261202 -->

## 暗室功率拟合与端口电流留出

Fresnel 的散射功率要从有物复数场与空场先相减再取模。以空场幅值拟合照明时，归档仪器相位零点需要独立参考。射频的探针预测由估计材料和漂移重算驱动电流，共用真实电流的探针传递值属于诊断。 [Dir5 数据和分数](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/breakthrough_20261202/dir5_phaseless_and_rf_cal/)

<!-- DIR2_DEBYE_CONFIRM_20261202 -->

## 跳频的传统候选与共同目标审计

DIR2 的开发回放修正了把传统末频图和空浴用全带目标重新选优的问题。主跳频按最新完整物理回代的原频前缀回报，另保存全带择优图用作诊断。 [开发勘误](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir2_multifreq_debye_weak_core_20261202/DEV_ERRATA_ZH.md)

<!-- DIR3_SAMPLING_ROUTED_AP_20261202 -->

## 历史半环路由的分母、对照与闭壳损耗

旧 9/9 为半环胜场，+30.2%/+28.9% 取含两个窄弧平局的 11 条条件。旧 full DR 对照同时改变了路由和反射形式。新的同底座、同 PR 与同秩随机路由在本轮独立检验。2.5λ 旧严格局部极小的 0.05 材料损耗证书与同读数下新无损证书分别保留。 [理论](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir3_sampling_routed_ap_20261202/theory.html) · [独立核验](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/dir3_sampling_routed_ap_20261202/verification.html)

<!-- CAYLEY_FIXEDPOINT_20261202 -->
## 圆盘自项加点非对角的 TM 虚部

某盘点混合核有负虚部方向，32²、8λ 时使背景 Cayley 的 2 范数达 1.119。完整盘元、原档案 deconvolved 脉冲和 TE 横向度量各自验收。 [理论](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/theory.html) · [谱数据](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/spectrum/EXACT_SPECTRA.csv)

<!-- EM_IRWRI_TV_GATE01_20261203 -->
## 九点 Helmholtz 的舍入残差与跨算子回归

固定材料可在九点 PDE 上取得近舍入误差的自洽解，原 VIE 的复场仍可能不同。真材料、零对偶且固定正 TV 时，非恒定真材沿收缩方向的一阶 TV 下降超过二次项变化。闭壳弱核的材料梯度在 32 步均指向负对比度，解释了非负盒内的空气锁定。 [原频审计和裁决](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/isp_xudong_20261203/dir3_em_irwri_tv/verdict.html)

<!-- phaseflow_rytov_dbim_20261203 -->

## 间隔留出与相位邻接

四个 Fresnel 单频间隔留出在真正相邻的同源接收角上没有合法边。把剩余端口重新当相邻会改变允许的角范围。端点平滑复积在一端真零仍有有界导数。 [边数及门控](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/isp_xudong_20261203/dir1_phaseflow_sdri/cases.html)

## Fresnel 3D Cylinder 的有效高度与名义 IoU

原封 $z=0$ Cylinder 形态分数使用读图的标称中心。真实 PP 上下照射配对给出 +36.75 mm 的有效高度。由全训练行计算的居中镜面对称模型复波误差下界分别是官方 71.42% 和原始 69.73%。已知物体平移后的有限距离全波复算和原盲测各自保存。改用新摆位后的材料形态需注明高度的来源和本实物的曝光史。 [相位、独立标尺、原封评分与诊断](../port_maxwell_gpu_fresnel_20261207/refine/CYLINDER_ZH.md)


## 三维 FFT-CIE-I 的 CuPy 复材料边界投影

新薄壳需要复介电盒。第一件在该分支对 Python 整数端点调用 `cupy.clip`，尚未更新材料便触发 `AttributeError`。将边界参数先用同一数组库转为数组后，端点和求得的驻点仍按原目标一同选择。修复后第二件在 T4 完成 208、425、121 步，各阶段达到原系数精度门，封存复波重解的原状态相对残差最大为 (3.36\times10^{-7})。第一件的初次失败作为软件记录，复跑继续用原合法数据和相同预算。 [共同 CIE-I 源码](../port_maxwell_gpu_fresnel_20261207/refine/cie3d.py) · [统一比较冻结合同](../paper2_unified_benchmark_20261208/FREEZE_ZH.md)

初次异常的材料已用原输入和预算重跑并封存。修复后的 126.19 秒拟合把原论文系数日程跑到结尾，实际留出误差写入逐材料账本。


## E23　开关板 ΔP 星点、旁路与双臂分支

原共用并联短线注入在合成测试中使已表征负载变化最高 90%（2p）。独立星点支路和同一 \(q\) 终止下的 p 态双差是物理校核。在 4 GHz 附近，相同原波可对应不同无源解；原波 <2% 也不能排除错把 q 侧尾部当材料。另存候选、独立 q 真值与第三串联臂。 [反例及规程](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_hardware_bench_20261209/#regime-iii)


<!-- PORT_MAXWELL_REGIME3_DISPERSIVE_CLOSURE_20261209 -->
## Regime III 的竞争根告警和成像门

实验 4 的高频告警计的是竞争被动根；已选分支的错支要另用封存真值评分。可观测性还要区分同面恒定尾部和状态相关尾部。匹配负载上的 2 fF 电路门并不能代替 3D 退化门；20 fF 的通过正例依赖独立实际工作点表征。 [原波、反例和三维闭环](../port_maxwell_regime3_dispersive_closure_20261209/index.html)


<!-- PORT_MAXWELL_VVNA_STRONG_CONTROLS_20261210 -->

## 归档自由 S 的第二阶段已传递局部信息

父轮 Virtual VNA 的自由性位于第一阶段。第二阶段传入原波 Jacobian 的 Fisher 白化和残差的一阶投影。比较新增协方差前须分别配对该实现、居中的 Fisher 目标和标量无权目标。 [配对证据](../port_maxwell_vvna_strong_controls_20261210/index.html)

<!-- PM_HIGHRES_3D_20261211 -->

## 原 Figure 10、11 的单频网格范围

原单频 6³ 对照来自不同阵列、材料和数据。新四频结果另外登记，给出精确的体积表示上限和逐体素 IoU 敏感度。[三维报告](../port_maxwell_highres_3d_benchmark_20261211/index.html) · [数据与复算](../port_maxwell_highres_3d_benchmark_20261211/handoff.html)


<!-- PM_P2_SPECTRAL_20261212 -->
## 端口加载与固定点收敛

母 T4 的两件官方 3D FFT-CIE-I 在第 10 步的原频审计已迟到，预算内最佳为第 5 步。阶段逾期不证明固定材料迭代发散。附原 24³ 材料的独立谱界和同支撑、共同步数的 PS-CIE-I 重放。 [研究报告](../pm_ext_p2_fixedpoint_spectral_20261212/index.html) · [证明](../pm_ext_p2_fixedpoint_spectral_20261212/theory.html) · [复算](../pm_ext_p2_fixedpoint_spectral_20261212/handoff.html)


<!-- PM_P1_PFSOM_20261212 -->

## 端口盲电流与材料弱方向

寄生增量空间须先投影到主动空间的正交补。复互易反馈在盲输入上消失，输出落在共轭空间。3 GHz 闭腔的 82.3% 指真锚材料切线的旧终点误差份额。检验压制须同时看弱方向平方误差除整件真材平方范数、内部与未见复波。[中文报告](../pm_ext_p1_pfsom_20261212/index.html) · [理论](../pm_ext_p1_pfsom_20261212/theory.html) · [复算](../pm_ext_p1_pfsom_20261212/handoff.html)


<!-- PM_P4_TOTAL_COVARIANCE_20261212 -->
## V8 表 7 的两套网格误差与闭腔参考

70 dB 的 26.67σ／12.60σ 是 12³／24³ 的 24 个材料频点投影差中位数。16³／32³ 对应 18.34σ／8.84σ。闭腔 0.407／0.513 以 6³ 计分且权重已含标量模型误差。1.375° 来自已知上游的独立扫描。§3.2 的六件中有两件不等端口对照，256% 对应四口通带。[研究报告](../pm_ext_p4_noise_norm_bae_20261212/index.html) · [推导](../pm_ext_p4_noise_norm_bae_20261212/theory.html) · [交接](../pm_ext_p4_noise_norm_bae_20261212/handoff.html)


<!-- PM_P8_CAUSAL_20261212 -->
## v8 第 8 页尖峰的负载归属

按原数组，256.422%→2.282% 是四端口双通带。逐频未通过的是两端口陷波 6.638%。原扩展六件含两件非共振。正实 VF 的 12/12 来自解封前追加的扩阶规则，初始限 8 阶只过 11/12。 [中文报告](../pm_ext_p8_causal_loewner_debye_20261212/index.html) · [三场切片](../pm_ext_p8_causal_loewner_debye_20261212/viewer.html) · [复算](../pm_ext_p8_causal_loewner_debye_20261212/handoff.html)

<!-- PM_P3_MANIFOLD_20261212 -->

## 低频材料预测能否识别高频隐藏端符号

P3 核实 V8 开关板 0.231% / 0.176% 是首件 Touchstone 跨三个外载，另三 DUT 重放为 0.237% / 0.188%。有限图表转成病态齐次矩阵会污染读出，保留 679 个直接复算和 C2 断图 SVD 的 99 个无效材料读出。SDP 对偶证书认证输入相关矩阵的最优解。 [主报告](../pm_ext_p3_manifold_riemannian_20261212/index.html) · [校准](../pm_ext_p3_manifold_riemannian_20261212/calibration/index.html) · [复现](../pm_ext_p3_manifold_riemannian_20261212/handoff.html)


<!-- PM_P6_RWG_20261212 -->

## P6　V8 第 5.2 节与加载场归一化

增加 16.35 dB 来自 30 码空场的单 PEC 面对闭腔。86 到 53 来自 15 码开发件近场对闭腔，同条件回波增加 1.464 dB，秩还含开发件网格误差地板。P6 预扫的入射端电流归一化使导数少一半，已在生成观测前修正重扫。延长预算时，标定组留出分母须用同一主动补偿的空场，已从原预测重评。两份旧表保存在 data/pre_fix。原复电流矩点源有非无源情形，另列辐射电阻配平对照。[中文报告](../pm_ext_p6_mom_tcm_vsie_20261212/index.html) · [交互谱](../pm_ext_p6_mom_tcm_vsie_20261212/explore.html) · [复现](../pm_ext_p6_mom_tcm_vsie_20261212/handoff.html)


<!-- PM_P7_CLOSED_LOOP_20261212 -->
## 材料信息、盲波外推和计时的区别

母 24 码按空场网络选本，与逐码材料 D-opt 分列。已知材料的贪心值也不是成像上界。固定采时少码不代表节时，须扣除决策和仪器开销。 [报告](../pm_ext_p7_adaptive_codebook_20261212/index.html) · [三维查看器](../pm_ext_p7_adaptive_codebook_20261212/viewer.html) · [复算](../pm_ext_p7_adaptive_codebook_20261212/handoff.html)

<!-- PM_P3_V2_SIEGEL_20261212 -->

## 什么时候能证明隐藏端的符号选对了？

P3-v2 的 B04、80 dB 第一频，九码几何解的真值割有唯一离散最优，普通 SDP 却严格不紧。旧六件的预测对偶和真值对偶不能混用。D24 只有原端口，X15 允许换线，不能把换接当成免费的等价观测。 [报告](../pm_ext_p3_v2_siegel_symplectic_flagship_20261212/index.html) · [切片](../pm_ext_p3_v2_siegel_symplectic_flagship_20261212/atlas.html) · [交接](../pm_ext_p3_v2_siegel_symplectic_flagship_20261212/handoff.html)


<!-- PM_P6V2_TCM_20261212 -->

## P6-v2　隐口测量任务与等回波口径

F 保留三态，T、M、R 可逐码调谐。M、R 对 F 的主合同均 6/6，对 T 为 2/6 和 5/6。保持隐藏带位置不足以保持读出。每频等空场首返与球差分，未知物体回波另列。模态早期 reconT 导出覆盖已用全模重放修复，旧值保留。曲面评分的复噪声断言已校正，拟合和选型不受影响。[主报告](../pm_ext_p6_v2_mom_tcm_codesign_20261212/index.html) · [切片与复波](../pm_ext_p6_v2_mom_tcm_codesign_20261212/explore.html) · [交接](../pm_ext_p6_v2_mom_tcm_codesign_20261212/handoff.html)


<!-- PM_P4_ADAPTIVE_V2_20261212 -->
## 物理修正、错档识别和装置先验必须分开归因

P4 训练误差均值没有直接加到 H1/H2。旧材料直接换细网读出会破坏原来的误差抵消。闭腔的母重放为 0.5131，同入口本轮机器为 0.5142，静态名义电路已能显著降低此误差。精确端接和匹配网格负对照需分开。[报告](../pm_ext_p4_v2_adaptive_norm_bae_20261212/index.html) · [推导](../pm_ext_p4_v2_adaptive_norm_bae_20261212/theory.html) · [交接](../pm_ext_p4_v2_adaptive_norm_bae_20261212/handoff.html)


<!-- PM_P2_V2_20261212 -->
## 高对比三维与端口耗散 P2-v2

P2-v2 合成开发首版的行优先复权右乘遗漏转置，开发第一轮两条软波臂仅留作错误记录。实增广核对后修正。完整端口块 Krylov 可能保持子空间不变。Fresnel 旧 CIE-I 计时含大量逐列回退，区分阶段、原波复核与固定材料谱。 [报告](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/index.html) · [证明](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/theory.html) · [复算](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/handoff.html)


<!-- PM_P8_V2_CAUSAL_20261212 -->
## P8-v2　格间与三维判断的边界

原 P8 采样点最坏 1.383%，14,001 点复查升到 3.274%。非色散法没有原生三场，离线同谱投影不得改写其复波预测。16³/32³ 真投影的子格读出改善不计为盲成像成功。d4 的三组两点反例是额外物性干预，不是新增独立几何。 [中文报告](../pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/index.html) · [交互剖面](../pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/viewer.html) · [复算](../pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212/handoff.html)

<!-- PM_P5V2_CROSS_GRID_20261212 -->

## 跨网端口学习与独立坐标场

粗格重复分割和子体素分割应分别评分。固定粗块数时，按每块真阳性体素数降序可得粗格 IoU 的可达上限。历史 CPU 与当前加速设备的时长比不能归因给网络。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/index.html) · [复现](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/handoff.html)


<!-- PM_P7_V2_REALTIME_20261212 -->
## 实时选码与加载方向的证据

首轮 27.7 ms 只对即使决策免费也有增益的九个条件求临界时间的中位数。S03 的合格终点仍可在相同训练目标下被额外扫描提供的初值改进。局部幅度 Fisher 增强仍可损伤位置、材料和双留出。控制器方差、真值全码上限和成像指标分列。Windows 首版移植错用旋转符号，随机卷积测试已在正式运行前拦截，修正后两频相对误差低于 1.48×10⁻⁷。 [中文报告](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/index.html) · [时延曲线](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/phase.html) · [三维材料](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/viewer.html) · [复算](../pm_ext_p7_v2_realtime_adaptive_oed_20261212/handoff.html)


<!-- PM_P2_V2_RESONANCE_20261212 -->
## 114 模闭腔的盲测与端口可见性

硬电流 CIE 在闭腔和开域应用不同内核。固定预测跨两个真值同时低于相对误差 t，要求真值波差严格小于 t 乘两个扣空场范数之和。实测 TwoCubes 原生 LM 后续降低 PP 仍可损害带外 TP，不能用已见 TP 反选较早一步。 [报告](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/index.html) · [定理](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/theory.html) · [切片](../pm_ext_p2_v2_highcontrast_fixedpoint_20261212/resonance/viewer.html)

<!-- PM_P5V2_SUBCELL_20261212 -->

## 子体素学习和独立确认

高 Q 闭腔的边缘化均值更新在四件上一次也未受理。只比较该共同均值会高估细化收益。另对照直接物理均值及其上完全匹配的三臂细化。Fresnel 210 秒内完成拟合与 210 秒内包含带外读出为两份时钟，分开报告。 [结果](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/refinement/index.html) · [复算](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/refinement/handoff.html)


<!-- PM_P1V2_20261212 -->

## 材料惩罚、活动集和计算上限分开比较

3 GHz 闭腔六件同机 12 秒且至多 45 次评估，原生弱量 0.1433，单换根号罚 0.1830，同惩罚配活动集 0.0753。放宽评估数仍给 12 秒，原生降至 0.0942。分组常值对照也有收益，不能据此认定逐位置增益是必要机制。另将两态网络等波族提升到材料。原 82.31% 弱误差中只有 12.77% 投在第 1、3 档二态转三态新增的 16 维内，限定在这个固定空间的最优修正有独立下界。四频时钟曾将预算字典键传入时间查找，导致末点冒充前缀。封存前用数值秒数和逐步时间复算，补做 37 个短档与 3 个长档读出。保留原结果和校正清单。四频活动集根号臂在 18 个原停止条件上都降低训练差波，弱平方只改善 2 个。峰值 9 原生误差的可检占比中位数达 84.1%。两件固定天线实物未见主试验收益。[报告](../pm_ext_p1_v2_pfsom_breakthrough_20261212/index.html) · [推导与界限](../pm_ext_p1_v2_pfsom_breakthrough_20261212/theory.html) · [复现](../pm_ext_p1_v2_pfsom_breakthrough_20261212/handoff.html)

<!-- PM_P5V2_NATIVE_20261212 -->

## 全域细网材料与端口可辨识性

母合同 12³ 体平均误差、粗格重复 IoU 与真实 24³ 材料误差、原生 IoU 分列。既有 native4 用粗格误差与细格 IoU，本轮另以 fine4 记录两项均在细格计算。高 Q 闭腔须对比直接均值和确定性三线性细化。实测共相位翻转角是参考波扰动边界，不能当作测得的仪器漂移。 [结果](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/native/index.html) · [复算](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/native/handoff.html)

<!-- PM_P5V2_VISIBLE_PRIOR_20261212 -->

## 材料退化、开关公差和实物计时

训练端相同扰动经岭算子后强度也可能改变。两套训练成绩只能在同一输入上比较。210 秒的在线输出需在截止前完整预测，额外补算的历史状态只用作事后对照。 [结果](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/denoise/index.html) · [复算](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/denoise/handoff.html)

<!-- PM_P5V2_LOCALFIELD_20261213 -->

## 局域场与细节可辨性

两条路径即使输入和粗网完全相同，稀疏转置乘的求和顺序也可在细网引入约 1e−12 级差别并放大。保留同机首次运行及排序归约重放，不能把同输入的轨迹差归因于前端校准。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/localfield/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/localfield/handoff.html)

<!-- PM_P5V2_TRAJECTORY_20261213 -->

## 反演轨迹与体素内细节

极化率坐标仅用于计算候选，必须复算原复波。第六轮的 X 隐藏物理试探，与第五轮改用原 χ 坐标的 X 含义不同。非互易去嵌需全矩阵，病态传递阵会破坏浮点下的逐位一致。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/trajectory/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/trajectory/handoff.html)

<!-- PM_P5V2_MOMENTS_20261213 -->

## 体素内可辨性与复波外推

第七轮 X 只抹去分阶分辨率差异，仍然读取试探。V 是第六轮主法原样重放。正则分辨率、未加权切线能量和实际端口预测错误要分列。保矩先验在滤波和裁切后要重新检查矩偏差。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/moments/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/moments/handoff.html)

<!-- PM_P5V2_TRANSFER_20261213 -->

## 跨频训练与零样本相干导数

第八轮的 4.20 GHz 属于训练与拟合，真正外推是 4.60 GHz。V 保持旧两步，A 的开发选择为三步，另读共同两步。实测 PP 下的相干正则并不保证未见 TP 原波改善。 [报告](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/transfer/index.html) · [交接](../pm_ext_p5_v2_physics_learning_breakthrough_20261212/transfer/handoff.html)

<!-- TMTT_ACTIVE_20261213 -->

## 不断开待测网络时，哪些误差仍能校准？

旧 f05 在 5.00 和 5.02 间跳变。固定候选权重可消除该开关。正常故障效率 1 仍可有 1.602% 误差。公开实测 DUT 级联的是仿真开关。16 项可换接参照和一般 5+1 有不同物理权限。SDP 最优不能证明桥声明或实际方向正确。 [主文](../tmtt_active_calibration_flagship_20261213/index.html) · [理论](../tmtt_active_calibration_flagship_20261213/theory.html) · [复算](../tmtt_active_calibration_flagship_20261213/handoff.html)


<!-- PILLAR3_PEC_20261213 -->
## 全波金属腔的端口阻尼与体素恢复

首个 PEC 模以下可有局域受迫波。馈线截止与腔本征频率分开。数据切线余弦、材料梯度余弦和非线性联合恢复需各自验证。 [论文](../tap_highq_port_damping_flagship_20261213/index.html) · [证明](../tap_highq_port_damping_flagship_20261213/theory.html) · [数据](../tap_highq_port_damping_flagship_20261213/handoff.html)


<!-- TAP_TCM_20261213 -->

## Pillar 2　校准与验证条件

S1 每频 20 码的空场秩上限 45，S2、S3 各 67。两批主图像与清洁双波各 3/8。换接增益不能从旧开域倍率外推。VV 初版校准干预的估网和反演空网络不一致，五组重算，留档 data/errata。主盲测无此问题。[主文](../tap_tcm_hardware_codesign_flagship_20261213/index.html) · [切片](../tap_tcm_hardware_codesign_flagship_20261213/explore.html) · [复现](../tap_tcm_hardware_codesign_flagship_20261213/handoff.html)


<!-- PAPER_C_INTERVENTIONS_20261215 -->
## Paper C · 保持连接的最少校准干预

一般前端至少五态。已知互易存在四态例外。无源排支不能验证跨面隔离。四口表征的时变对照计监测与额外物理标准，状态锁定时全部失败。 [研究](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/paper_c_interventions_20261215/) · [交接](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/paper_c_interventions_20261215/handoff.html)


<!-- PAPER_B_PLTCM_20261213 -->

## Paper B　控制组和频率定义

式 (17) 纸面 H 在 3 GHz，旧实现四频，历史赢家不同。S1 空场每频 20 上界 45，频间可重分配时为 47。B2 更换分解后重算，B1 纠正 D、E 标签并保留初版。双配平不保证未知介质等回波。 [主文](../paper_b_pltcm_robust_design_20261213/index.html) · [逐件体视图](../paper_b_pltcm_robust_design_20261213/explore.html) · [复现](../paper_b_pltcm_robust_design_20261213/handoff.html)

<!-- VPD_PAPER_A_EVIDENCE -->
## Paper A · 虚拟端口阻尼与频序对照

原硬件切换用 Split，纯 VPD 另跑。单频余弦翻正、有限步成功区域与最终自由体素恢复应分列。亮块阈值的必要性针对所有 H 的统一保证。 [报告](../tap_highq_port_damping_flagship_20261213/vpd_evidence/index.html) · [复算](../tap_highq_port_damping_flagship_20261213/vpd_evidence/handoff.html)


<!-- PaperB_observability_20261216 -->
## Paper B　时序和初值

同一 S2 早期时序与共同候选池时序的球秩分别为 77、76。两者消元后均为 63。独立场的双回波等式失配，绝对谱尚未收敛。G3 逐频改善，四口虚拟阻尼未恢复。 [研究结果](../paper_b_observability_p0p1_validation_20261216/index.html) · [复现](../paper_b_observability_p0p1_validation_20261216/handoff.html)


<!-- PaperB_absolute_20261216 -->
## Paper B　严格双回波

幅度缩小不足以证实两项等式。原剖分与材料区增强后 S2 球背景全谱差 2.90%，完整导数差 10.70%。可共用码表，驻留须另行标定。 [研究结果](../paper_b_absolute_spectrum_20261216/index.html) · [复现](../paper_b_absolute_spectrum_20261216/handoff.html)


<!-- abc_mechanism_20261216 -->
## 三篇论文的复算口径

A 的 submit 在段内接受之前，未被接受的试探也可能合法返回。B 的球已知秩 77 和 76 分属原始与候选池时序。C 的 fine 对应 G2，4 GHz 开窗 0.580% 来自 vertical 即 G3。0.265240% 和 0.258500% 来自不同实现。原结果均保留。 [研究结果](../abc_mechanism_audit_20261216/index.html) · [复现](../abc_mechanism_audit_20261216/handoff.html)
