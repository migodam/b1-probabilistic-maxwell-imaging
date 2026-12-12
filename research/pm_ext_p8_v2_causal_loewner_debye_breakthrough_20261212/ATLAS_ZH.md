# 全部体模、极点与留出图册

[研究结论](REPORT_ZH.md) · [推导](THEORY_ZH.md) · [离线交互剖面](viewer.html) · [计算与复现](HANDOFF_ZH.md)

## 三维材料与解剖位置

每一件都有三套同物理位置的图。第一、二列分别比较双极主方法和补充谱先验与 32³ 体积分数真值。每套三排为介电极限、弛豫总强度、直流电导，色标分别固定为 1–26、0–52、0–1.5 S/m。每排按 xy、xz、yz 展示真值与 16³ 原格估计。坐标是细格零起点索引，粗格取其整除 2 的位置。第三列为全部六法在 3.5 和 7.2 GHz 的复介电切片，实部 1–65，虚部 0–25。超出上端的值在图上饱和，全部数值保留在数组中。切面穿过特殊区域在相应轴上占据面积最大的位置，由评分端在预测封存后统一选取。

|体模|双极三场|附加谱先验三场|六法复介电对比|
|---|---|---|---|
|d1　偏心高损耗核|[切片](figures/b_d1_params.png) · [PDF](figures/b_d1_params.pdf)|[切片](figures/b_d1_prior.png) · [PDF](figures/b_d1_prior.pdf)|[切片](figures/b_d1_spectrum.png) · [PDF](figures/b_d1_spectrum.pdf)|
|d2　封闭空气腔|[切片](figures/b_d2_params.png) · [PDF](figures/b_d2_params.pdf)|[切片](figures/b_d2_prior.png) · [PDF](figures/b_d2_prior.pdf)|[切片](figures/b_d2_spectrum.png) · [PDF](figures/b_d2_spectrum.pdf)|
|d3　脂肪与高含水双团|[切片](figures/b_d3_params.png) · [PDF](figures/b_d3_params.pdf)|[切片](figures/b_d3_prior.png) · [PDF](figures/b_d3_prior.pdf)|[切片](figures/b_d3_spectrum.png) · [PDF](figures/b_d3_spectrum.pdf)|
|d4　弱色散脂肪体|[切片](figures/b_d4_params.png) · [PDF](figures/b_d4_params.pdf)|[切片](figures/b_d4_prior.png) · [PDF](figures/b_d4_prior.pdf)|[切片](figures/b_d4_spectrum.png) · [PDF](figures/b_d4_spectrum.pdf)|
|u1　可变 τ 的偏心核|[切片](figures/b_u1_params.png) · [PDF](figures/b_u1_params.pdf)|[切片](figures/b_u1_prior.png) · [PDF](figures/b_u1_prior.pdf)|[切片](figures/b_u1_spectrum.png) · [PDF](figures/b_u1_spectrum.pdf)|
|u2　可变 τ 的双团|[切片](figures/b_u2_params.png) · [PDF](figures/b_u2_params.pdf)|[切片](figures/b_u2_prior.png) · [PDF](figures/b_u2_prior.pdf)|[切片](figures/b_u2_spectrum.png) · [PDF](figures/b_u2_spectrum.pdf)|
|u3　Cole–Cole 多叶体|[切片](figures/b_u3_params.png) · [PDF](figures/b_u3_params.pdf)|[切片](figures/b_u3_prior.png) · [PDF](figures/b_u3_prior.pdf)|[切片](figures/b_u3_spectrum.png) · [PDF](figures/b_u3_spectrum.pdf)|
|u4　Cole–Cole 微小夹杂|[切片](figures/b_u4_params.png) · [PDF](figures/b_u4_params.pdf)|[切片](figures/b_u4_prior.png) · [PDF](figures/b_u4_prior.pdf)|[切片](figures/b_u4_spectrum.png) · [PDF](figures/b_u4_spectrum.pdf)|

![体积和重叠度。每行第一列给出 3.5 GHz 参考体积，后六列分别给出估计与参考的体积比以及三维交并比。](figures/b_volumes.png)

[三维占据图](figures/b_volumes.png) · [PDF](figures/b_volumes.pdf)。采用相对浴液对比度幅值不小于 30% 的统一阈值。占据体不同于异常组织本身。空腔也可能满足幅值门。三种门限的数值见[主方法](evidence/b_scores.csv)和[补充方法](evidence/cone_scores.csv)。

## 外推曲线和原始波预测

![已曝光几何 d1 至 d4 在特殊区域内的实部和损耗。右边阴影为带外点，连线只作引导。](figures/b_extrapolation_d.png)

![独立多组织体 u1 至 u4 的同口径外推。特殊区只在离线求平均时使用。](figures/b_extrapolation_u.png)

[已曝光几何](figures/b_extrapolation_d.png) · [PDF](figures/b_extrapolation_d.pdf) · [独立几何](figures/b_extrapolation_u.png) · [PDF](figures/b_extrapolation_u.pdf) · [留出复波与三场胜负](figures/b_waves.png) · [PDF](figures/b_waves.pdf)。七点谱线是区域平均材料量，原始波在不同频率重新求场。详见[逐频数值](evidence/b_frequency.csv)与[补充谱臂](evidence/cone_frequency.csv)。

## 宽带可辨识性与离散

|物理问题|图件|依据|
|---|---|---|
|频带扩大后能保留多少材料方向|[信息谱](figures/information.png) · [PDF](figures/information.pdf)|[谱矩阵](evidence/info_spectral.csv)|
|更换常复与换网格，波差哪个更大|[信号比相图](figures/dispersion_grid.png) · [PDF](figures/dispersion_grid.pdf)|[逐件波差](evidence/b_check_ratios.csv)|
|已知粗格真谱，怎样展开到 32³|[共同界面](figures/subcell.png) · [PDF](figures/subcell.pdf)|[离线替换](evidence/b_check_subcell.csv)|
|已知区域权重，弛豫强度能分离吗|[区域下界](figures/interfaces.png) · [PDF](figures/interfaces.pdf)|[区域误差](evidence/region_grid.csv)|

[网格和界面分步对照](figures/b_transfer.png) · [PDF](figures/b_transfer.pdf) · [H2 和 H12 逐件变化](evidence/b_transfer.csv)

## 弱色散与定量极限

[两点材料与误判曲线](figures/b_pair.png) · [PDF](figures/b_pair.pdf) · [全波距离](evidence/pair_distances.csv)

[可重组部分与弛豫时间](figures/b_span.png) · [PDF](figures/b_span.pdf) · [投影误差](evidence/b_span.csv) · [谱质心](evidence/b_relaxation.csv)

## 宽带校准

|物理问题|图件|依据|
|---|---|---|
|极点和零点接近时是否为伪峰|[极点零点](figures/a_pole_zero.png) · [PDF](figures/a_pole_zero.pdf)|[单组极点](evidence/a_modal.csv)|
|真陷波与双通带是否保留|[频响](figures/a_transmission.png) · [PDF](figures/a_transmission.pdf)|[电路真值](evidence/a_physical_modes.csv)|
|采样、密格、重复噪声是否一致|[逐件结果](figures/a_benchmark.png) · [PDF](figures/a_benchmark.pdf)|[成组结果](evidence/a_groups.csv)|
|故障鲁棒、漏峰和独立扩阶检验|[压力测试](figures/a_challenge.png) · [PDF](figures/a_challenge.pdf)|[追加组](evidence/a_supplement_summary.csv)|

PDF 包含矢量坐标和文字，三维表面及像素阵列按图元栅格化。作图源程序为 [a_plates](a_plates.py)、[a_stress](a_stress.py)、[physics_plates](physics_plates.py)、[interface_plates](interface_plates.py)、[b_plates](b_plates.py)、[limits_plates](limits_plates.py) 和 [transfer_plate](transfer_plate.py)。
