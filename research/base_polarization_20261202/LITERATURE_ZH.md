# 算子与基线的文献合同

- **SOM 与 FFT-TSOM。** Chen 的 SOM 从观测 Green 的 SVD 恢复显著奇异子空间中的确定性电流，在互补空间求剩余电流。Zhong 与 Chen 的 FFT-TSOM 再用低频 Fourier 模式限制辅助电流。两者的电流表示与本轮用 81 个模态表示未知实介电图是两个独立设计因素。[SOM 原论文](https://doi.org/10.1109/TGRS.2009.2025122) · [FFT-TSOM 原论文](https://doi.org/10.1109/TAP.2010.2103027) · [作者在 NUS 的书目](https://www.ece.nus.edu.sg/stfpage/elechenx/Publications.htm)
- **CIE-I。** Zhong 与 Xu 写出光滑重标后的状态残差，采用确定性电流及投影傅里叶余空间更新辅助电流。本轮继承改写、锁定电流及扩大模态的机制，使用本轮较小二维网格、实盒、步数和无显式平滑先验。复端口原物理重放另行计时。[Zhong 与 Xu 原文，第 2 节与式 8–13](https://www.mdpi.com/2313-433X/5/2/27)
- **DBIM。** Chew 与 Wang 在当前材料的畸变背景上重建对比分量。本轮计算当前全波状态和接收方向的伴随响应，形成对实参数的精确离散 Fréchet 导数，再解带阻尼的线性化子问题，并按原端口目标接受更新。[Chew 与 Wang 的论文记录及摘要](https://hub.hku.hk/handle/10722/182506)
- **EFDLM 与共享面通量。** Yin 等在已知无损材料的三维正演用 rooftop 基表示归一化的电通量密度，并用非线性级联网络修正初级散射。其第 II-A 节定义了 q=(ε−ε₀)/ε，说明如何通过基函数实现法向电通量连续。本轮保留物理变量和共享法向自由度，用二维矩形 RT0 与确定性全波方程。[EFDLM 作者全文](https://www.ece.nus.edu.sg/stfpage/elechenx/Papers/Yin_TAP_2022.pdf)
- **奇异自项。** 并矢 Green 在源区需要分布自项。胞心 VIE 主对照用同一个方格积分合同。RT0 使用弱旋度积分与共享面上测试。两套离散在测试函数、近场重构与极化电流矩上也有差别。[Yaghjian 原文及 NIST 存档](https://www.nist.gov/publications/electric-dyadic-greens-functions-source-region)

范围限于上述方法的原始定义。ScholarQA 的 Semantic Scholar 调用返回 HTTP 429，引用以作者全文、出版社原文和机构存档为依据。[检索回执](literature/scholarqa_collect.json)
