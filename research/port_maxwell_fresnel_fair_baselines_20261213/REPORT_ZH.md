# Institut Fresnel 3D 公平基线复跑

两件实物的 FFT-CIE-I 跑完两阶段后，48³ 带外 TP 误差为 **64.09% / 68.99%**，完整运行各用约 24 分钟。210 秒内，CG 是三条新重跑方法中带外误差最低的一条，分别为 **66.80% / 67.31%**。因此，母稿应同时列固定预算和完整运行成绩。归档低频续推 DBIM–LM 的 48³ 带外误差为 **55.70% / 52.97%**。各方法的误差和用时见下表。

这次比较只改变求解日程和对照方法。TwoCubes 与 CubeSpheres 使用 V8 的同一套实测 PP 波、独立 TwoSpheres 转移定标、160 mm 盒和 24³ 反演网格。训练覆盖 4.00–7.25 GHz 的 13 个 PP 频点，去掉 5.25 GHz。评分汇总 7.50、7.75、8.00 GHz 的 6,561 个 TP 复数通道，先累加误差平方再对实测波范数归一化。48³ 读出把 24³ 材料每轴复制两次，再求原方程。体积 IoU 以 χ≥0.50 为恢复支撑，对名义几何按亚体素占积计交集。连续 χ Rel-L2 以名义体素平均对比度为参照。 [官方实测来源](https://doi.org/10.1088/0266-5611/25/2/024001) · [冻结设计](DESIGN_ZH.md)

## 原表中的 CIE-I 只完成了多少工作

旧脚本在第 1、2、3、5、10 步重解全部 13 个训练频率，完成一次原波审核才允许更新入选材料。两件实物各有五次重解，合计 201.44、199.42 秒，前四次占 160.16、155.37 秒。第 10 步已生成材料，但第五次全盒重解返回时已超过 210 秒。旧表采用第 5 步的已审核材料，峰值对比度只有 0.070、0.085。这些数字说明旧表测到的是每次审核都计费的求解日程。第 5 步端点不足以代表完整 FFT-CIE-I 的成像质量。 [原始计时逐步复算](evidence/historical_cie_audit_clock.csv) · [母轮核查 §6.1](../pm_ext_p2_fixedpoint_spectral_20261212/REPORT_ZH.md)

本轮按材料完成时间封存 210 秒端点。第一次计算时钟包括合法数据读取、方法初始化、优化和方法所需的物理解算。封存后以原未移位 VIE 重解，核算物理残差和带外 TP，读出时间单列。CG 在冻结场更新产生材料时计时，继续迭代所需的激发场重解计入完整运行。DBIM–LM 内部的原方程解用于构造及接受更新，也计入求解。 [复现入口](REPRODUCE.md)

本轮所有新计时来自同一台 Colab Tesla T4（15 GiB 显存，Xeon 2.00 GHz，Python 3.13.18，CuPy 14.0.1）。各方法顺序运行，CUDA 上下文启动单独记录。原 DBIM–LM 行来自另外的归档 T4 运行，精度和同机计时分列。 [运行回执](evidence/runs/target-01/cie/fit.json)

## 方法配置

- **FFT-CIE-I** 按 Zhong–Xu 的电流与介电对比度交替更新。第一阶段用较低 Fourier 阶数和较大的 β，第二阶段承接已有系数，扩大支持并降低 β。本文复用的配置为 (mF = 6，β = 6) 到 (mF = 10，β = 1)。 [原算法 §2](https://www.mdpi.com/2313-433X/5/2/27)
- **FFT-TSOM** 从最低拟合频率反传所得的材料出发，保留观测给定的确定性电流，以两档 Fourier 支持估计其余电流。状态项使用未移位方程。 [原算法](https://doi.org/10.1109/TAP.2010.2103027) · [实现说明](FFT_TSOM_METHOD.md)
- **Chaumet–Belkebir CG** 用拟合波反传初始化，在固定激发场上做极化率共轭梯度更新，再为下一步刷新激发场。共用 24³ 模型和定标，使用实极化率盒及互易接收侧的激发场。 [原算法 §3–4](https://doi.org/10.1088/0266-5611/25/2/024003) · [实现说明](CG_METHOD.md)
- **DBIM–LM** 分列直接 24³ 和 12³→24³ 低频续推。母报告封存的精度成绩照列。同机复跑以 TwoCubes 核查两套计时及 210 秒端点。 [同机计时](evidence/dbim_timing.csv)

## 可替换 Table 6 的成绩

CG 的 210 秒行按冻结场产生材料的步数计。该步的全场刷新继续计入完整运行。归档 DBIM 的直接法在两件上各接受 2 个精更新，整次拟合用时 213.40、210.62 秒。续推法先在 12³ 接受 14、15 个更新，再在 24³ 各接受 4 个更新，整次拟合用时 210.52、210.36 秒。归档全程包含超出时限而未入选的试探，其最后一个精网格更新时间按各自阶段记账。

### Table 6(a). 210 s material checkpoints / 210 秒内的材料端点

| Target / 实物 | Method / 方法 | Steps / 更新数 | Checkpoint s / 封存秒 | TP 24³ | TP 48³ | χ Rel-L2 | Volume IoU / 体积交并比 | VIE residual / 残差 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TwoCubes | 3D FFT-CIE-I | 175 | 209.46 | 92.25% | 92.06% | 0.7511 | 0.0474 | 4e-06 |
| TwoCubes | 3D FFT-TSOM | 261 | 209.47 | 95.25% | 95.15% | 0.8038 | 0.0000 | 2.6e-06 |
| TwoCubes | Chaumet–Belkebir CG | 22 | 205.74 | 68.91% | 66.80% | 0.3870 | 0.6982 | 4e-06 |
| TwoCubes | DBIM–LM 24³ (archive / 归档) | 2 | — | 79.61% | 78.99% | 0.5761 | 0.5923 | 8.5e-06 |
| TwoCubes | DBIM–LM 12³→24³ (archive / 归档) | 14+4 | — | 54.55% | 55.70% | 0.3954 | 0.7148 | 4e-06 |
| CubeSpheres | 3D FFT-CIE-I | 179 | 209.16 | 83.47% | 82.54% | 0.6761 | 0.3186 | 2.7e-06 |
| CubeSpheres | 3D FFT-TSOM | 260 | 209.54 | 87.82% | 87.18% | 0.7031 | 0.2249 | 3.5e-06 |
| CubeSpheres | Chaumet–Belkebir CG | 21 | 205.20 | 69.52% | 67.31% | 0.6887 | 0.3601 | 3.9e-06 |
| CubeSpheres | DBIM–LM 24³ (archive / 归档) | 2 | — | 81.58% | 81.00% | 0.6964 | 0.2433 | 7.3e-06 |
| CubeSpheres | DBIM–LM 12³→24³ (archive / 归档) | 15+4 | — | 54.15% | 52.97% | 0.6200 | 0.4136 | 4e-06 |

### Table 6(b). Terminal rerun estimates / 完整复跑端点

| Target / 实物 | Method / 方法 | Steps / 更新数 | Fit wall s / 全程秒 | TP 24³ | TP 48³ | χ Rel-L2 | Volume IoU / 体积交并比 | VIE residual / 残差 | Stop / 停机 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TwoCubes | 3D FFT-CIE-I | 222+1000 | 1458.72 | 65.63% | 64.09% | 0.4167 | 0.6880 | 3.8e-06 | Stage cap / 阶段触顶 |
| TwoCubes | 3D FFT-TSOM | 595+312 | 729.51 | 76.28% | 75.29% | 0.5264 | 0.6377 | 4e-06 | Stage tolerances / 阶段容差 |
| TwoCubes | Chaumet–Belkebir CG | 200 | 2012.85 | 93.96% | 104.59% | 2.0766 | 0.4835 | 4e-06 | Iteration cap / 迭代上限 |
| CubeSpheres | 3D FFT-CIE-I | 209+1000 | 1441.83 | 70.82% | 68.99% | 0.6552 | 0.3632 | 4e-06 | Stage cap / 阶段触顶 |
| CubeSpheres | 3D FFT-TSOM | 536+182 | 575.90 | 71.35% | 69.98% | 0.6389 | 0.3693 | 4e-06 | Stage tolerances / 阶段容差 |
| CubeSpheres | Chaumet–Belkebir CG | 200 | 2022.67 | 67.25% | 65.87% | 1.0249 | 0.3239 | 4e-06 | Iteration cap / 迭代上限 |

完整运行按各法的原定容差或迭代上限出表。Table 6(b) 的终点与 Table 6(a) 的归档 DBIM 用时不同。数值 VIE 残差和相对实测波的预测误差分别报告。 [全部端点](evidence/scores.csv) · [阶段端点](evidence/stage_audits.csv) · [逐频残差](evidence/state_audits.csv)

## 第一阶段和完整运行回答不同的问题

**原表低估了 FFT-CIE-I 的完整运行表现。** TwoCubes 和 CubeSpheres 在 210 秒内分别产生 175、179 次更新，24³ 带外 TP 误差为 92.25%、83.47%。第一阶段到第 222、209 步才满足系数容差，单独跑完第一阶段对带外波的改善很小。随后扩大 Fourier 支持并减小 β，带外 TP 降至 65.63%、70.82%，48³ 读出为 64.09%、68.99%。TwoCubes 的体积 IoU 达到 0.688，接近归档续推 DBIM–LM 的 0.715。第二阶段两件各跑满 1,000 步，最后的系数变化均约 1.21×10⁻³，略高于 10⁻³ 停机容差。完整运行用时约 24 分钟。 [阶段端点](evidence/stage_audits.csv)

**FFT-TSOM 较早达到自己的两阶段停机容差。** TwoCubes 共 907 步、729.51 秒，CubeSpheres 共 718 步、575.90 秒。TwoCubes 的 48³ 带外误差为 75.29%，IoU 为 0.638。CubeSpheres 分别为 69.98% 和 0.369，带外误差与完整 CIE-I 相差约 1 个百分点。两法都通过截断电流系数推进材料，在每步用传播算子和接收算子更新电流。CG 在材料更新后要刷新激发场。DBIM–LM 使用隐式 Jacobian 乘积，并以低频粗网格续推前期的材料更新。各法单步承担的物理工作不同，直接比较迭代数会混淆成本。 [求解与审核计时](evidence/scores.csv)

**CG 在 210 秒内给出了具有竞争力的材料，长跑效果随实物而变。** TwoCubes 的第 22 步在 205.74 秒产出，IoU 为 0.698，48³ 带外 TP 为 66.80%。到第 200 步，训练 PP 误差从 31.38% 降到 23.75%，48³ TP 误差却升至 104.59%。与此同时，48³ 预测 TP 的范数从实测的 0.563 倍升到 1.275 倍，两档前向网格预测差的范数从实测范数的 5.61% 升到 48.78%。24³ 本身的带外误差也从 68.91% 升到 93.96%。在 CubeSpheres 上，48³ TP 从 67.31% 改善到 65.87%，同期连续材料 Rel-L2 从 0.689 升到 1.025，IoU 从 0.360 降到 0.324。两件实物的 CG 都跑满了 200 步。原方程收据验证了每份材料的数值读出，带外波则检验它对实际新测量的预测。 [逐频与总体复波](evidence/wave_scores.csv) · [材料与网格差](evidence/scores.csv)

**Cylinder 仍按原名义位姿单列。** 既有名义摆放的 24³ 带外 TP 约为 100.2%–104.1%。原低频镜像相位诊断给出 +36.75 mm 的有效高度，随后按该高度反演时，IoU 达 0.819，高频留出 TP 误差为 161.2%。有曝光后的位姿诊断可解释形状偏差，仍须用独立波检验是否恢复可外推的材料。 [Cylinder 归档复核](../port_maxwell_full_audit_remediation_20261211/D_FRESNEL_ZH.md)

## TwoCubes 的 DBIM–LM 同机计时复查

| TwoCubes, same T4 / 同机 | Steps / 更新数 | Checkpoint s / 封存秒 | Fit wall s / 拟合秒 | Audit s / 核验秒 | TP 24³ | TP 48³ | χ Rel-L2 | Volume IoU / 体积交并比 | VIE residual / 残差 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DBIM–LM 24³ | 2 | 132.49 | 211.74 | 34.94 | 79.61% | 78.99% | 0.5761 | 0.5923 | 4e-06 |
| DBIM–LM 12³→24³ | 16+4 | 189.95 | 210.53 | 42.77 | 54.64% | 55.74% | 0.4072 | 0.7148 | 4e-06 |

两次复跑都在 210 秒内封存了最后一个合格材料，随后结束了跨过时限的试探。续推法在 12³ 网格用 4.00–5.00 GHz 的五个 PP 频点，粗网阶段实际用 45.10 秒。两种方法的最后合格材料在 132.49、189.95 秒产出，完成整次拟合分别用 211.74、210.53 秒。续推的 48³ TP 误差为 55.74%，与归档的 55.70% 接近。 [同机逐项计时](evidence/dbim_timing.csv)

在同一个 TwoCubes 上，210 秒 CG 的 χ Rel-L2 为 **0.3870**，低于同机续推 DBIM–LM 的 **0.4072**。CG 的体积 IoU 为 0.6982，续推为 0.7148，48³ 带外 TP 误差分别为 66.80% 和 55.74%。这个配对中，连续材料误差和带外波误差给出的排序不同。 [材料与波形评分](evidence/scores.csv) · [同机续推与直接法](evidence/dbim_timing.csv)

## 原方程核验

六个主运行的 12 个比较端点、四个阶段切换端点和两个 DBIM 同机复查端点，共 **18 份材料**，均完成 13 频训练复核及 24³/48³ 带外 TP 正演。逐频逐模式的最大原 VIE 相对残差为 **4.03×10⁻⁶**。主表端点的离线核验实测为 25.83–54.26 秒。独立复核直接对齐 IOP 原始复数列和封存预测的物理键，复算了带外成绩并核对了计时。 [逐频核验](evidence/state_audits.csv) · [评分与脚本](REPRODUCE.md)

## 可用于母稿的英文说明及图注

*The previous FFT-CIE-I run recomputed the original three-dimensional volume integral equation at iterations 1, 2, 3, 5, and 10 across all 13 training frequencies. These checks took 201.44 s for TwoCubes and 199.42 s for CubeSpheres, including the fifth check, which finished beyond the 210 s cutoff. The fifth iteration was the last audited estimate admitted for both objects. We now time the generation of material estimates and audit the saved estimates separately. All predictions use the original unshifted equation. The budget and terminal results are reported separately, with the number of updates and the reason for stopping.*

**Fig. 8.** Measured out-of-band cross-polarized fields at 7.50, 7.75, and 8.00 GHz and nominal volume IoU for TwoCubes and CubeSpheres. Pairs of markers show the 24³ and 48³ forward predictions from the same 24³ material. For the rerun methods, the left estimate is the latest available by 210 s and the right estimate is the terminal material. Shaded columns contain the archived DBIM–LM references. The dashed line denotes a zero-scattering prediction. [矢量图](figures/fig8_fresnel_fair_heldout.pdf)

**Fig. 9.** Orthogonal sections of measured-target reconstructions at the 210 s and terminal endpoints, with the archived 12³→24³ DBIM–LM continuation shown for reference. The color scale is shared across objects, methods, and slices. Dashed curves indicate the published nominal boundaries. [矢量图](figures/fig9_fresnel_fair_slices.pdf)

[复现步骤](REPRODUCE.md) · [完整源码与复现数据](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-fresnel-fair-baselines-20261213)
