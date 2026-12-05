# TE 与三维 Port–Maxwell 研究交接

2026-12-06 · Inv_SLAM

[可引用理论报告](index.html) · [已运行的全波先导](pilot.html) · [双网格规范](index.html#engine) · [源码与数据](pilot.html#replay)

## 结论与原始证据

- 二维 TE 有首项退极化各向异性。在相同物质椭圆的主轴交换中，轴向 TM 的首项与方向无关。直接变换到 D 保持原方程的相似谱，可证明的数值改善需来自守恒空间和纵向约束的消去。 [电场与通量推导](index.html#vie)
- 三维镜像偶的场域及馈路允许构造同奇偶通道完全等价、异奇偶通道符号相反的 $\pm\varepsilon_{xy}$ 样品。固定孔径的完整 $\Delta U$ 与 $\Delta Z$ 的材料雅可比同秩。反馈灵敏度可增可减，其幅度和目标回路及加载模态有关。 [反馈与镜像判据](index.html#feedback)
- 分块校准的平方最小割已有精确公式。绝对背景阻抗、标签间隔、离散符号距离和实际白化原波需各自核算。 [极化校准](index.html#calibration)
- 解析与代数诊断覆盖二维极化矩、两／三极化图割、被动两端口镜像反馈和复数分式波伴随。全波先导完成二维 TE/TM、三维 PEC 腔及开域／PEC 平面三组试验。腔体网格精度门槛未过，有限电流模的实物加载板尚待采集。 [核验输出](theorem_checks.json) · [数值先导](pilot.html)

## 从哪个原数据重放

二维用 **base_polarization_tmte5_20261202**，复用 73／109 点的守恒重放和共享面跳量证据。查 **bp2_20261202_ellipse_TE_pw18x36_train12x24_noise05**。该 NPZ 在本工作树缺少，原 Release 有复现入口。三维用 **srap_vector12** 的 **hemi_00** 与 **plane_grid_00** 验证旧 dyadic FFT 模型。紧凑二维 TM 使用 **port_maxwell_v3_compact** 的 **near_ridge__pec__425mhz__compact_v1** 等独立视图。 [实验手册](../experiment_handbook/) · [二维公开复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/base-polarization-20261202)

从新三组数据接续，查 **pmv2d_ellipse_pilot_20261206**、**pmv3d_cavity_pilot_20261206** 和 **pmv3d_openpec_pilot_20261206**。腔体的在线入口是 cavity_inputs.npz，冻结预测后从 cavity_scoring.npz 和 cavity_offline.json 评分。32、40、48 点原生波及共同空场阻抗的加密对照已保留。后续加密优先解决空场阻抗变化，然后独立验证真实金属馈电的极化和互耦。 [验收与记录项](index.html#engine) · [数据伴随位置](pilot.html#replay)

