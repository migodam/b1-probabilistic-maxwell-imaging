# 文献排重与原始证据

**检索截至 2026 年 12 月 2 日（新加坡）。** 与本题代数最接近的是一般线性干扰投影与 2026 年局部 EIT 的 ROI 外材料投影。与本题物理最接近的是已知非均匀宿主中的差分全波微波反演，以及从微波粗图构造第二阶段掩膜。下表限定各篇已有结论所需的输入、所消去的对象以及可与本轮比较的部分。

## 从已知宿主、参考测量到同次盲反演

| 原始研究 | 原文支持与本轮关系 | 证据入口 |
|---|---|---|
| Zhong、Zardi、Salucci、Oliveri、Massa，*Multiscaling Differential Contraction Integral Method for Inverse Scattering Problems With Inhomogeneous Media*，2023 | §2 式 (1)–(6) 明给宿主空间介电率，求宿主场和差分对比度。式 (4) 同时含目标项和宿主介质乘总场变化的回馈项。DCIE 版本避免显式求非均匀宿主 Green 函数。未知宿主的入口差别在宿主如何取得以及估计误差能否被补偿。多次散射已在该差分模型中。 | A，[§2 全文](https://arxiv.org/html/2211.15618#S2) · [期刊 DOI](https://doi.org/10.1109/TMTT.2023.3251573) |
| Haynes、Stang、Moghaddam，*Real-time Microwave Imaging of Differential Temperature for Thermal Therapy Monitoring*，2014 | 热疗水槽实验用升温后的总端口与未加热基线相减，由畸变或近似背景场对微扰成像。基线在参考状态实际采得。单次未知强宿主中的第一阶段只能产生计算基线，须承担与真实宿主的差。 | A，[原文式 (12)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4145147/) · [DOI](https://doi.org/10.1109/TBME.2014.2307072) |
| Shea、Kosmas、Van Veen、Hagness，*Contrast-enhanced microwave imaging of breast tumors: a computational study using 3-D realistic numerical phantoms*，2010 | §4.2 算法 1 在每次 DBIM 更新计算当前背景场与 Green 函数，形成实测场减计算背景场的残差。§4.3 用两组增强前后测量分别做 DBIM，再将材料图相减。前者是已有的背景迭代，后者依赖两份状态数据。文章还说明初始背景含先验皮肤和平均介电特性。 | A，[算法 1、§4.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC2951614/) · [DOI](https://doi.org/10.1088/0266-5611/26/7/074009) |
| Chew、Wang，*Reconstruction of two-dimensional permittivity distribution using the distorted Born iterative method*，1990 | 二维介电率逆散射 DBIM 原始论文，数值比较 BIM／DBIM 的收敛和噪声响应。把现态作为畸变背景具有明确先例。上行 Shea 原文列出了实际背景重解和差场算法。 | B，[作者机构馆藏摘要](https://hub.hku.hk/handle/10722/182506) · [DOI](https://doi.org/10.1109/42.56334) |
| Z. Zhang 等，*Two-Step Iterative Medical Microwave Tomography*，2024 | 低分辨率微波反演给出第二步的介电图和空间掩膜，高分辨率阶段重点更新异常及边沿。空间划分、粗到细两阶段本身已有实施。该论文的掩膜在材料域，本轮主对照进一步考查同一划分下数据域的宿主切线消元。 | A，[§1–2](https://www.mdpi.com/1424-8220/24/21/6897) · [DOI](https://doi.org/10.3390/s24216897) |
| Tivive、Bouzerdoum、Amin，*A Subspace Projection Approach for Wall Clutter Mitigation in Through-the-Wall Radar Imaging*，2015 | 经典电磁杂波研究已在缺少纯背景测量时，从观测矩阵中估计高能干扰子空间并投影。这里的向量来自频率–空间观测矩阵分解。本题的向量由当前非线性材料估计的全波导数产生。两者均会面临干扰与真实信号重叠。 | A，[作者原稿](https://www35.homepage.villanova.edu/moeness.amin/paper_pdf/tivive_bouser_amin_SubProjApp_April2015.pdf) · [DOI](https://doi.org/10.1109/TGRS.2014.2355211) |

## 哪些工作已经投影了干扰材料的 Jacobian

| 原始研究 | 原文支持与本轮关系 | 证据入口 |
|---|---|---|
| Jääskeläinen、Toivanen、Hänninen、Kolehmainen、Hyvönen，*Projection-Based Preprocessing for Electrical Impedance Tomography to Reduce the Effect of Electrode Contacts*，2025 | 式 (15) 以电极接触强度 Jacobian 的列空间构造正交补，同时作用于电极观测和前向映射。作者还试验电极位置投影，观察到若干错误初值下接触子空间相近，并在水槽实验中模拟参考测量。其外推到强散射体几何时需要重新检验子空间随状态变化的程度。 | A，[全文与式 (15)](https://arxiv.org/html/2412.15009v1) · [期刊 DOI](https://doi.org/10.1137/24M1719517) |
| Jääskeläinen、Vavilov、Toivanen、Hänninen、Kolehmainen、Hyvönen，*Local electrical impedance tomography via projections*，2026 | §4.2 按预给空间划分，将 ROI 外的**材料导数**组成 nuisance，按单元质量或先验协方差加权，截取左奇异向量后同时剥离数据和模型。§5 的差分基线可数值模拟，也可实测。§6.3 用头形水槽，图 9 的外区伪影减少，同时目标对比度与形状受损。它直接覆盖“高维外部材料、截秩、正交补和弱目标损失”这条机制链。 | A，[§4–6 原文](https://arxiv.org/html/2601.14198v1#S4) · [期刊 DOI](https://doi.org/10.1088/1361-6420/aeabcf) |
| Hakula、Hirvi、Hyvönen、Jääskeläinen、Kolehmainen，*Projections for handling uncertainties and enabling domain truncation in diffuse optical tomography*，2026，本文引用作者预印本 | §3 区分探头耦合低维子空间、ROI 外高维组织吸收扰动，以及组织基线错设时两个 Jacobian 差的主方向。后两类直接涉及材料与模型误差。实验在给定解剖和线性化的漫射光学仿真中进行。 | A，[作者原文 §3](https://arxiv.org/html/2604.26548v1#S3) · [预印本 DOI](https://doi.org/10.48550/arXiv.2604.26548) |
| Calvetti、Hyvönen、Kolehmainen、Somersalo，*Spotlight Inversion by Orthogonal Projections*，2026 | 在分块线性逆问题中消去或减轻 nuisance，给出高斯条件化、边缘化、极限及投影的关系，并在椭圆 PDE 与局部扇束 X 射线层析上举例。一般线性投影与高斯极限已有理论先例。本轮需要另对非线性重解、错支撑及有限宿主边界移动定量。 | A，[作者全文](https://arxiv.org/html/2509.15512v1) · [期刊 DOI](https://doi.org/10.1137/25M1807150) |

## 交替、变量投影和 Schur 消元

| 原始研究 | 原文支持与本轮关系 | 证据入口 |
|---|---|---|
| Golub、Pereyra，*The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate*，1973 | 非线性基函数中有一组未知系数线性出现，可在给定非线性参数时消去线性系数。宿主和弱材料同时进入 Maxwell 总场。本轮每个线性化子问题可以剖面，整个材料前向并不具有该精确可分形式。 | B，[期刊原始摘要、卷期](https://epubs.siam.org/doi/abs/10.1137/0710036?journalCode=sjnaam) |
| Ruhe、Wedin，*Algorithms for Separable Nonlinear Least Squares Problems*，1980 | 讨论分块 GN 的顺次更新、与完整 GN 的比较、渐近收敛及 QR 算法。不同日程可以改变收敛，不能把与全像素 GN 的全部差异归入投影。 | B，[作者期刊摘要与 DOI](https://doi.org/10.1137/1022057) |
| Aravkin、van Leeuwen，*Estimating nuisance parameters in inverse problems*，2012 | 定理 2.1 要求 nuisance 驻点附近的块 Hessian 正定等条件，给出局部约化目标的一、二阶导数。文中全波形反演的例子处理源参数及噪声。非线性宿主的一小步和每次精确求到局部 nuisance 驻点，是不同的算法合同。 | A，[原文定理 2.1](https://arxiv.org/pdf/1206.6532#page=3) · [DOI](https://doi.org/10.1088/0266-5611/28/11/115016) |
| Shearer、Gilbert，*A generalization of variable elimination for separable inverse problems beyond least squares*，2013 | §2–4 讨论约化、半约化、盒约束、块消元与 QR。§5 明确区分只改变线性代数消元和实际修改试探点。固定同一自由集、阻尼和线性化后，Schur 与联合解一致。活动物性盒、先裁剪、分时接受带来的差异应另计。 | A，[作者全文 §2–5](https://arxiv.org/abs/1302.0441) · [DOI](https://doi.org/10.1088/0266-5611/29/4/045003) |

## 判定与检索范围

1. **材料投影本身优先归于已有工作。** 预定 ROI 的导数分块、加权选秩以及目标保留量损失，2026 年 EIT／漫射光学原文均已明示。在满、半环 TM 数据上从**同次训练观测的当前反演材料**重复估计宿主，再以实际材料步、空气腔、独立端口和配对阴性裁决恢复效果，是这里接受检验的组合。[局部 EIT](https://doi.org/10.1088/1361-6420/aeabcf) · [漫射光学](https://arxiv.org/abs/2604.26548)
2. **已知宿主的优势要在输入上解释。** 存在已知宿主但完整包含多次散射的微波方法，也存在只使用计算参考的 EIT 方法。由同次场推断强宿主会引入支撑、切线和非线性偏差。训练差场的大小无法检验这些误差是否被分给弱区。[差分微波方程](https://arxiv.org/html/2211.15618#S2) · [EIT 的参考选择](https://arxiv.org/html/2601.14198v1#S5)
3. **同一线性模型可独立校验。** 同基、同惩罚、同自由集的联合 GN 和精确消元应给同一更新。在线消融还需同初态、同分割和相同预算的无投影交替法。即使这两关都过，干扰与目标重合时的可辨识性仍取决于数据，原频残差下降也不能单独排除伪目标。[变量消元](https://doi.org/10.1088/0266-5611/29/4/045003) · [本轮条件与反例](THEORY_ZH.md)

ScholarQA CLI 对五组英文检索词各查论文和全文片段，限制为每组 5 篇论文、2 条片段，无年份或场刊过滤。检索词涵盖电极与局部 EIT 投影、非均匀背景差分微波、基线温变与两阶段 DBIM、可分 GN、漫射光学 nuisance Jacobian。Semantic Scholar 首轮提供 6 个不同候选记录，10 项检索操作中 8 项遇到 HTTP 429。随后按参考文献、标题、发表机构与 DOI 补查上述原始文章，按 DOI／预印本对应关系去重。A 表示检查了直接支持该条判断的原文公式、方法或实验，B 表示直接核对了原作者摘要。表中“本轮关系”系本研究依据输入合同作的推论。

选入的 14 篇逐项用 ScholarQA 批量核对身份。Calvetti 等的期刊 DOI 在 Semantic Scholar 未独立解析，用同作者同题的 arXiv:2509.15512 记录和 SIAM 正刊相互核验。Zhong 等的预印本在 2022 年，期刊卷期为 2023 年。Golub–Pereyra 的聚合条目标记 1972 年，SIAM 卷期为 1973 年 4 月。本文使用正式卷期年。以上查重限于所检索的原文，未评估全部语种、专利、学位论文或未收录工作。[Zhong 等期刊馆藏](https://iris.unitn.it/handle/11572/383112) · [Golub–Pereyra 卷期](https://epubs.siam.org/doi/10.1137/0710036) · [Calvetti 等正刊](https://epubs.siam.org/doi/full/10.1137/25M1807150)
