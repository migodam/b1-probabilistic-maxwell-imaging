# TE 与三维 Port–Maxwell 研究交接

2026-12-06 · Inv_SLAM

[可引用报告](index.html) · [双网格规范](index.html#engine) · [三组实验合同](index.html#experiments) · [源码与数字](index.html#reproduce)

## 结论与原始证据

- 二维 TE 有首项退极化各向异性。在相同物质椭圆的主轴交换中，轴向 TM 的首项与方向无关。直接变换到 D 保持原方程的相似谱，可证明的数值改善需来自守恒空间和纵向约束的消去。 [电场与通量推导](index.html#vie)
- 三维镜像偶的场域及馈路允许构造同奇偶通道完全等价、异奇偶通道符号相反的 $\pm\varepsilon_{xy}$ 样品。固定孔径的完整 $\Delta U$ 与 $\Delta Z$ 的材料雅可比同秩。反馈灵敏度可增可减，其幅度和目标回路及加载模态有关。 [反馈与镜像判据](index.html#feedback)
- 分块校准的平方最小割已有精确公式。绝对背景阻抗、标签间隔、离散符号距离和实际白化原波需各自核算。 [极化校准](index.html#calibration)
- 本轮复算覆盖二维椭圆解析矩、两／三极化图割的穷举、被动两端口反号及比例、带掩码和白化的复数分式波伴随。解析与代数诊断已经运行。全波三组和实物加载板尚待采集。 [核验输出](theorem_checks.json)

## 从哪个原数据重放

二维用 **base_polarization_tmte5_20261202**，复用 73／109 点的守恒重放和共享面跳量证据。查 **bp2_20261202_ellipse_TE_pw18x36_train12x24_noise05**。该 NPZ 在本工作树缺少，原 Release 有复现入口。三维用 **srap_vector12** 的 **hemi_00** 与 **plane_grid_00** 验证旧 dyadic FFT 模型。紧凑二维 TM 使用 **port_maxwell_v3_compact** 的 **near_ridge__pec__425mhz__compact_v1** 等独立视图。 [实验手册](../experiment_handbook/) · [二维公开复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/base-polarization-20261202)

在独立真值上先验证无靶、镜像偶目标和非零交叉重叠，再封存镜像奇张量的正、零、负配对。对照同时记录复差分信号、无回路效应、交叉斜率的两个加载因子以及双留出端口。实验记录以独立对象计数。使用历史标本先完成算子回归，新的对照沿用同一份原始波及成本记录。 [验收与记录项](index.html#engine)

独立反证核查了端口符号、未表征天线互耦的规范反例和紧支撑暗源的背景权重。Neon 已进入隔离 CLI 项目读取证据，首轮超时，重试返回配额耗尽，未取得完整书面意见。
