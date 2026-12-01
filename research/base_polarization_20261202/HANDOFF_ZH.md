# 研究交接

引用名为《二维 TM／TE 的形状、基函数与反演误差》，Inv_SLAM，2026-12-02。[可引用正文](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/base_polarization_20261202/) · [冻结复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/base-polarization-20261202)

- 本组五件材料的十份观测来自真正独立的二维 TM 和 TE 有限体积全波。重新比较算法时复用 `run/obs` 的完整 ID。正文的形状基选择属于这五件单频无耗标本。 [矩阵](index.html#matching)
- 主结论是高斯可用低频材料基，台阶椭圆需要同时查看粗前向，闭壳、尖角细缝和分离小体先受测试基的几何误差下限约束。TE 共享面的零跳没有保证真实轮廓或复端口改善。 [内部场和界面](index.html#interface)
- 240 条合法反演轨迹用相同训练物理端口封存。TM 椭圆 24² 的原带噪目标给出两个严格局部极小的二阶数值证据，未做区间证明。其他配置的重启结果度量初值和预算影响。 [误差归因](evidence/attribution.csv) · [椭圆二阶复核](evidence/ellipse_basin_audit.json)
- 选择一个标本复核时，先打开 `preflight_matrix.csv` 的完整 ID，再比 `preflight/ID.npz` 的复误差向量与 `scored` 的独立细网端口。看真实界面时对应 `interface_metrics.csv` 以及近顶的双网报告。 [复现说明](reproduce.html)

源码中保留扩展形状、阵列和界面采样的入口。若需要独立泛化证据，应给新的边界与噪声划分并另生成没有暴露过的物体。
