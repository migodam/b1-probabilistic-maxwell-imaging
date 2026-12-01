# 图与轨迹数组

[主报告](REPORT_PART1_ZH.md) · [复现](REPRODUCE_ZH.md) · [独立审计](ASTRA_FINAL_ZH.md)

## 剂量与电尺寸

独立开发件显示电尺寸窗和公开再照明代理下的光学深度。中远程定义为单元中心距至少半个成像窗。右图比较其原核范数与自项幅度变化。

![冻结剂量与复波数 Green 核的变化](figures/dose_window.png)

[PDF](figures/dose_window.pdf) · [逐件核变化](results/DEVELOPMENT_KERNEL_DIAGNOSTIC.json)

## 电尺寸、材料对比度、SNR 与孔径

热图填色为相同电流空间的有损臂减无损臂。每格列出观测胜负。对比度图每档只有一件物体、三个配对条件。孔径与噪声图每格有五件物体。

![四个电尺寸下的模拟恢复图谱](figures/electrical_phase.png)

[电尺寸相图 PDF](figures/electrical_phase.pdf) · [恢复门与未见场 PDF](figures/recovery_basins.pdf) · [跨队列区间 PDF](figures/factorial_intervals.pdf) · [绘图数据](results/PHASE_POINTS.csv)

## 三个改善例与两个退化例

每幅保留同色标四格材料图和封存真值。迭代曲线记录真实原频训练误差和目标内部 L2。各臂圆点标出按真实原目标选出的已付费候选。例子按封存的全图差选出，主要用于解释个案。

### 008 全环 10% 的异质团簇

![008 全环 10% 的异质团簇四格材料与迭代曲线](figures/diagnostic_01_benefit_va1_hold_008__full10_vl_soft_cie.png)

[PDF](figures/diagnostic_01_benefit_va1_hold_008__full10_vl_soft_cie.pdf) · [逐候选曲线](figures/diagnostic_01_benefit_va1_hold_008__full10_vl_soft_cie.csv)

### 007 全环 10% 的多连通体

![007 全环 10% 的多连通体四格材料与迭代曲线](figures/diagnostic_02_benefit_va1_hold_007__full10_vl_soft_cie.png)

[PDF](figures/diagnostic_02_benefit_va1_hold_007__full10_vl_soft_cie.pdf) · [逐候选曲线](figures/diagnostic_02_benefit_va1_hold_007__full10_vl_soft_cie.csv)

### 012 180° 半环 10% 的多连通体

![012 180° 半环 10% 的多连通体四格材料与迭代曲线](figures/diagnostic_03_benefit_va1_hold_012__half10_vl_hard_cie.png)

[PDF](figures/diagnostic_03_benefit_va1_hold_012__half10_vl_hard_cie.pdf) · [逐候选曲线](figures/diagnostic_03_benefit_va1_hold_012__half10_vl_hard_cie.csv)

### 000 180° 半环 10% 的双环

![000 180° 半环 10% 的双环四格材料与迭代曲线](figures/diagnostic_04_regression_va1_hold_000__half10_vl_soft_cie.png)

[PDF](figures/diagnostic_04_regression_va1_hold_000__half10_vl_soft_cie.pdf) · [逐候选曲线](figures/diagnostic_04_regression_va1_hold_000__half10_vl_soft_cie.csv)

### 001 180° 半环 10% 的开口腔

![001 180° 半环 10% 的开口腔四格材料与迭代曲线](figures/diagnostic_05_regression_va1_hold_001__half10_vl_hard_cie.png)

[PDF](figures/diagnostic_05_regression_va1_hold_001__half10_vl_hard_cie.pdf) · [逐候选曲线](figures/diagnostic_05_regression_va1_hold_001__half10_vl_hard_cie.csv)

## Fresnel 22 条盲成像

八种方法全部使用同一对比度色标。每个条件标示原物理首优与可用的未见源、未见接收误差。

[六页完整 PDF](figures/fresnel_blind.pdf) · [第 1 页](figures/fresnel_blind_page_01.png) · [第 2 页](figures/fresnel_blind_page_02.png) · [第 3 页](figures/fresnel_blind_page_03.png) · [第 4 页](figures/fresnel_blind_page_04.png) · [第 5 页](figures/fresnel_blind_page_05.png) · [第 6 页](figures/fresnel_blind_page_06.png)
