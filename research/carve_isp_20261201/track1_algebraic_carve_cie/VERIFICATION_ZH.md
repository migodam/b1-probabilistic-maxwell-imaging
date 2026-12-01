# Track 1 独立核验回执

Sol 核验以封存代码、原始物理网格、训练掩码与公开端口独立计算。Astra Max 核对代数、公理范围和每轮否证。Neon 的隔离证据仅含已曝光开发读数、公开原文与源程序。主裁决依赖封存材料、独立暗室端口与完整配对统计。

## 原方程、求解器与基线

- 独立 12² 显式矩阵回放真实 $E_b,S_b,G_b$、伴随、带符号代数及差分源/总电流坐标的误差最大 $2.04\times10^{-15}$。R2 电流系数方向的有限差分梯度相对误差 $1.12\times10^{-9}$。构造探针查了拒胚资格、迟到候选与开方门，独立数值验证了自适应 Fourier 壳和碎片拒绝条件。 [全量数值](verification/solver_algebra_and_selection.json)
- 5² 原盘元核以精确复数背景求解，网格搜索与解析复移位、实极点保护、两格反例和全盒/小盒证书互相核对。小盒有严格收缩见证 .914096，同样材料的完整实盒在该范数族内没有严格见证。 [逐行与全盒](verification/SIGNED_CONTRACTION_GRID.json)
- R0 两套开发共 22 个作业回放 459 张候选复场。独立原格源残差最大 $2.83\times10^{-15}$，训练复场相对差 $3.58\times10^{-15}$。R1 的 140 张已计算候选也通过延迟资格及数值核验。 [R0 独立回放](verification/R0_PUBLIC_REPLAY.json)
- 6λ 开发原频验收复算三张非空气 96² 候选，三次九点稀疏分解，144 个原方程支撑消元 RHS。以独立 NumPy 全域原方程核算，逐源残差最大 $1.522\times10^{-9}$，复场相对差 $2.049\times10^{-15}$。 [大格核验](verification/LARGE_DEVELOPMENT_PUBLIC_REPLAY.json)
- Austria 与 2001 Fresnel 各一条正式见证共 16 个臂次，逐候选以独立 SciPy 复算 418 次。原网格逐源残差最大 $2.17\times10^{-14}$，训练复场差 $2.72\times10^{-14}$。2005 Fresnel 的另一套见证所有八臂通过。 [Austria 与 2001](verification/CONFIRMATION_AUSTRIA_FRESNEL_REPLAY.json) · [2005 见证](verification/CONFIRMATION_FRESNEL2005_REPLAY.json)

## 观测、切分与便携性

111 套训练观测的 B、S、Y、逐源掩码、原端口 ID、内核及公共 ROI 逐元素登记。全部 16 条 Fresnel 的两套独立物理边和反向互易边与训练均无交集。便携包在独立目录从作者 `.exp` 重建 22 套暗室观测与 38 个评估切分，可加载本轮全部 111 条输入，完成独立短程开发的在线、封存评分与统计。 [输入指纹](verification/PUBLIC_INPUTS_SHA256.json) · [Fresnel 逐边回执](verification/FRESNEL_MASKS.json)

三个在线见证分别覆盖跨网格合成、Fresnel 和 96² 单频。Python 文件访问核验未观察到真值、封存源收或原始暗室文件读取。在该 Fresnel 见证的非观测格写入 $10^6-10^6 i$，Carve 和 VL-Soft-CIE 的所有候选材料与训练预测逐元素不变。 [实际文件访问和掩码探针](verification/PUBLIC_ONLY_RUNTIME.json)

## Neon 隔离审稿

Neon CLI 返回已验证的 gemini-4-neon-high 独立响应，记录 60 个工具步骤，用时 773.10 秒。读取源码、12² 数值回执和一份 32²／20 发／40 收的原始开发观测，从原 NPZ 复算全满掩码和复数组范数。4² 独立试算再现 R0/R2 方程、场和梯度链式的机器精度一致，并发现不同欧氏坐标下的迭代路径可差很大，某个四维低频空间映射后有 47.20% 的相对泄漏量。它还测得同开发观测的交错验证列线性插值相对残差 .1776，连续扇区 .4860。这是内层选择的独立性局限。冻结暗室最终端口仍从未参与调参。 [审稿范围与结果](verification/NEON_PUBLIC.json)

审稿的 8² 自项反例使用的最小分母 .2193 低于实际运行保护 .25，且测的是一个位移的普通二范数及谱半径。该反例支持拒绝普遍收缩主张。精确的带权无穷范数定理及小盒物理见证仍由各自的前提控制。状态权重的因果解释通过开发同胚干预检验。隔离现场 PDF 未成功下载，Neon 对 CIE Eq. 16 只读到保存的出版来源与代码。主线程和 Astra 对出版原文及 D-NIE／MS-DCIE 作者原稿另行核对。 [理论与原文](THEORY_ALGEBRA_CARVE_ZH.md) · [原文列表](literature/PRIMARY_SOURCES.md)

## 终盘见证

正式七条独立见证横跨原强散射、新闭环、新分离体、Austria、6λ 与两个年代的 Fresnel。56 个臂次中重新求解或直接验证 894 个原网格状态和复场，对 6λ 另外 22 张未存整块电流的候选复算原目标。所有见证通过。最大逐源原方程残差为 $5.781\times10^{-10}$，原复场相对差为 $7.241\times10^{-14}$，目标绝对差为 $2.088\times10^{-14}$。实际守门事件另复核七次。 [独立汇总与原回执索引](verification/CONFIRMATION_INDEPENDENT_SUMMARY.json)

严格同空间在显式 IDFT 实际采样中验到相对差 $6.47\times10^{-16}$，逐源最小二乘投影相对差最大 $5.63\times10^{-13}$，正常方程残差 $1.12\times10^{-14}$。正式补充的 103 套均验收原频选点和独立端口。刷新复核起点材料逐元素核对 24 组。 [坐标矩阵复核](verification/common_origin_comparison.json) · [刷新起点配对](verification/REFRESH_PAIR_WITNESS.json)
