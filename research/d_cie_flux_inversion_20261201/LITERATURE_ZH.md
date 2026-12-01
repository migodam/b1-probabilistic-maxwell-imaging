# 文献核对

## 已知材料正演和未知材料反演

Yin、Wang、Xu、Zhou、Zhong、Chen 的 EFDLM 以已知无损介电常数为输入，学习三维散射正演。文中的归一化电通量密度是物理电通量除以背景介电率 ε₀。第 II-A 节式 (1)–(18) 用体屋顶基函数表示通量和测试电场，式 (3) 的归一化对比度为 q=(ε−ε₀)/ε。介质界面无自由面电荷时，法向电通量连续，文中以此选择基函数和预测变量。该连续性条件还允许切向 D 在界面跳变。 [EFDLM 作者全文，§II-A](https://www.ece.nus.edu.sg/stfpage/elechenx/Papers/Yin_TAP_2022.pdf) · [DOI](https://doi.org/10.1109/TAP.2022.3145486)

第 II-B 节式 (21)–(26) 将测试后的入射场和一阶散射场同已知材料输入首个子网。式 (27)–(28) 用前一级输出和 VIE 残差推进级联。残差直接反馈完整的相互作用。第 III-C 节提高对比度测试的主要区间是 χ=1.5–2.5。第 IV 节讨论已知材料的学习正演在高对比介质上的限制和开销。盲反演恢复空腔需要独立的材料证据。 [EFDLM 作者全文，§II-B、§III-C、§IV](https://www.ece.nus.edu.sg/stfpage/elechenx/Papers/Yin_TAP_2022.pdf)

## 积分方程、奇异项和基线

- Zhong 与 Xu 的 2019 CIE-I 已把改写及 FFT-TSOM 用于三维全矢量问题。其式 (1)–(3) 表示原状态方程、三维 Green 并矢和带辅助参数 β 的改写。NIE 2016 提供早期等价改写及高对比 Austria 阶段设置。此轮的 β=1 消元等价直接来自公式。文献阶段规则在公共的 TE 采集和计时合同下也独立执行。 [CIE-I 原文](https://www.mdpi.com/2313-433X/5/2/27) · [NIE 作者存档](https://hal.science/hal-01294102)
- Green 并矢在源区含主值和依赖排除体几何的自项。球形和二维圆形排除对角因子分别是 1/3 和 1/2。相容三维体元可用 SWG 或 RT 型面通量基。RWG 用于三角表面的切向量。体元离散需要相容法向自由度及体 Green 配对。 [Yaghjian 原文与 NIST 存档](https://www.nist.gov/publications/electric-dyadic-greens-functions-source-region) · [SWG 体积分的 Duffy 积分研究](https://arxiv.org/abs/1708.04666)
- SOM 把测量谱确定的电流分量固定，再估计剩余分量。CSI 交替估计对比源和材料。DBIM 用当前材料中的畸变场与格林算子更新材料。实验的三条参照均采用相同的 TE 观测、实材料盒、正则与原频选择，具体适配见方法说明。 [SOM 论文](https://doi.org/10.1109/TGRS.2009.2025122) · [CSI 论文](https://doi.org/10.1088/0266-5611/13/6/013) · [DBIM 作者存档](https://hub.hku.hk/handle/10722/182506)

检索以这些公式和小规模机制消融为范围，作者全文、出版社和机构原文为判读来源。ScholarQA 的 Semantic Scholar 查询返回 HTTP 429，未用于支持结论。
