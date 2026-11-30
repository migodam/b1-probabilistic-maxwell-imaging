# 配对材料统计

每个材料先平均其配对观测差，再计算材料级平均改善和百分位区间。正值表示候选改善。高质量与失控是每个观测的事件数。精确检验未校正多重比较。

| 数值合同 | 候选／对照 | 证据来源 | 组 | 观测／材料 | 全图或未见源胜／负／平 | 平均改善 [95%] | 符号检验 p | 高质量数 | 失控数 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | Fresnel_2005_original | 6/3 | 2/1/0 | -0.08733 [-0.264, 0.00171] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | Fresnel_all | 6/3 | 2/1/0 | -0.08733 [-0.264, 0.00171] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | Austria_conditions | 6/1 | 1/0/0 | 0.01038 | — | 1/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R13_R14 | 72/72 | 39/32/1 | -0.03769 [-0.112, 0.0247] | 0.4767 | 17/14 | 7/2 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R13 | 48/48 | 28/19/1 | 0.001036 [-0.0574, 0.0503] | 0.243 | 11/8 | 4/2 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R13_R14/aperture_half | 24/24 | 14/10/0 | -0.008343 [-0.116, 0.075] | 0.5413 | 3/2 | 1/0 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 31/24/1 | -0.04861 [-0.139, 0.0311] | 0.4188 | 6/4 | 6/1 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R13/native_high_containing | 40/40 | 25/14/1 | 0.0013 [-0.0698, 0.0611] | 0.1081 | 5/3 | 3/1 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R13_R14/aperture_full | 48/48 | 25/22/1 | -0.05236 [-0.145, 0.0297] | 0.7709 | 14/12 | 6/2 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R13_R14/contrast_low | 16/16 | 8/8/0 | 0.0005519 [-0.00103, 0.00224] | 1 | 11/10 | 1/1 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R13/native_low | 8/8 | 3/5/0 | -0.0002834 [-0.00249, 0.00231] | 0.7266 | 6/5 | 1/1 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R14 | 24/24 | 11/13/0 | -0.1151 [-0.293, 0.036] | 0.8388 | 6/6 | 3/0 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R14/native_low | 8/8 | 5/3/0 | 0.001387 [-0.000623, 0.00351] | 0.7266 | 5/5 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R14/native_mixed | 8/8 | 5/3/0 | -0.1722 [-0.638, 0.204] | 0.7266 | 1/0 | 2/0 |
| cuda_graph/fp32/300/50/10.0 | vl_03/soft_cie | matched_new | R14/native_high | 8/8 | 1/7/0 | -0.1746 [-0.443, 0.00917] | 0.07031 | 0/1 | 1/0 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | Fresnel_2005_original | 6/3 | 2/1/0 | -0.1758 [-0.531, 0.00308] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | Fresnel_all | 6/3 | 2/1/0 | -0.1758 [-0.531, 0.00308] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | Austria_conditions | 6/1 | 1/0/0 | 0.06353 | — | 2/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R13_R14 | 72/72 | 22/49/1 | -0.5475 [-0.768, -0.339] | 0.00182 | 8/14 | 23/2 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R13 | 48/48 | 13/34/1 | -0.4735 [-0.712, -0.257] | 0.003088 | 6/8 | 15/2 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R13_R14/aperture_half | 24/24 | 7/17/0 | -0.6667 [-1.06, -0.324] | 0.06391 | 1/2 | 9/0 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 18/37/1 | -0.4056 [-0.596, -0.222] | 0.01445 | 3/4 | 16/1 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R13/native_high_containing | 40/40 | 12/27/1 | -0.4246 [-0.652, -0.209] | 0.0237 | 2/3 | 12/1 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R13_R14/aperture_full | 48/48 | 15/32/1 | -0.4879 [-0.76, -0.238] | 0.01862 | 7/12 | 14/2 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R13_R14/contrast_low | 16/16 | 4/12/0 | -1.044 [-1.74, -0.373] | 0.07681 | 5/10 | 7/1 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R13/native_low | 8/8 | 1/7/0 | -0.7179 [-1.53, -0.00801] | 0.07031 | 4/5 | 3/1 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R14 | 24/24 | 9/15/0 | -0.6955 [-1.13, -0.258] | 0.3075 | 2/6 | 8/0 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R14/native_low | 8/8 | 3/5/0 | -1.37 [-2.33, -0.348] | 0.7266 | 1/5 | 4/0 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R14/native_mixed | 8/8 | 2/6/0 | -0.5811 [-1.19, -0.0431] | 0.2891 | 0/0 | 3/0 |
| cuda_graph/fp32/300/50/10.0 | vl_10/soft_cie | matched_new | R14/native_high | 8/8 | 4/4/0 | -0.1353 [-0.467, 0.167] | 1 | 1/1 | 1/0 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | Fresnel_2005_original | 6/3 | 1/2/0 | -0.001742 [-0.00399, 0.000136] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | Fresnel_all | 6/3 | 1/2/0 | -0.001742 [-0.00399, 0.000136] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | Austria_conditions | 6/1 | 1/0/0 | 0.1206 | — | 3/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R13_R14 | 72/72 | 22/49/1 | -0.5475 [-0.768, -0.339] | 0.00182 | 8/14 | 23/2 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R13 | 48/48 | 13/34/1 | -0.4735 [-0.712, -0.257] | 0.003088 | 6/8 | 15/2 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R13_R14/aperture_half | 24/24 | 7/17/0 | -0.6667 [-1.06, -0.324] | 0.06391 | 1/2 | 9/0 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 18/37/1 | -0.4056 [-0.596, -0.222] | 0.01445 | 3/4 | 16/1 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R13/native_high_containing | 40/40 | 12/27/1 | -0.4246 [-0.652, -0.209] | 0.0237 | 2/3 | 12/1 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R13_R14/aperture_full | 48/48 | 15/32/1 | -0.4879 [-0.76, -0.238] | 0.01862 | 7/12 | 14/2 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R13_R14/contrast_low | 16/16 | 4/12/0 | -1.044 [-1.74, -0.373] | 0.07681 | 5/10 | 7/1 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R13/native_low | 8/8 | 1/7/0 | -0.7179 [-1.53, -0.00801] | 0.07031 | 4/5 | 3/1 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R14 | 24/24 | 9/15/0 | -0.6955 [-1.13, -0.258] | 0.3075 | 2/6 | 8/0 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R14/native_low | 8/8 | 3/5/0 | -1.37 [-2.33, -0.348] | 0.7266 | 1/5 | 4/0 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R14/native_mixed | 8/8 | 2/6/0 | -0.5811 [-1.19, -0.0431] | 0.2891 | 0/0 | 3/0 |
| cuda_graph/fp32/300/50/10.0 | adaptive_open/soft_cie | matched_new | R14/native_high | 8/8 | 4/4/0 | -0.1353 [-0.467, 0.167] | 1 | 1/1 | 1/0 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | Fresnel_2005_original | 6/3 | 2/1/0 | -0.1758 [-0.531, 0.00308] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | Fresnel_all | 6/3 | 2/1/0 | -0.1758 [-0.531, 0.00308] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | Austria_conditions | 6/1 | 1/0/0 | 0.06353 | — | 2/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R13_R14 | 72/72 | 21/50/1 | -0.5794 [-0.817, -0.355] | 0.0007668 | 10/14 | 22/2 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R13 | 48/48 | 14/33/1 | -0.4863 [-0.776, -0.227] | 0.007943 | 8/8 | 14/2 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R13_R14/aperture_half | 24/24 | 6/18/0 | -0.688 [-1.08, -0.346] | 0.02266 | 1/2 | 9/0 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 16/39/1 | -0.4531 [-0.643, -0.274] | 0.002667 | 5/4 | 16/1 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R13/native_high_containing | 40/40 | 12/27/1 | -0.4603 [-0.706, -0.23] | 0.0237 | 4/3 | 12/1 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R13_R14/aperture_full | 48/48 | 15/32/1 | -0.5252 [-0.831, -0.226] | 0.01862 | 9/12 | 13/2 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R13_R14/contrast_low | 16/16 | 5/11/0 | -1.022 [-1.89, -0.212] | 0.2101 | 5/10 | 6/1 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R13/native_low | 8/8 | 2/6/0 | -0.6164 [-1.86, 0.494] | 0.2891 | 4/5 | 2/1 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R14 | 24/24 | 7/17/0 | -0.7656 [-1.2, -0.351] | 0.06391 | 2/6 | 8/0 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R14/native_low | 8/8 | 3/5/0 | -1.427 [-2.41, -0.35] | 0.7266 | 1/5 | 4/0 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R14/native_mixed | 8/8 | 1/7/0 | -0.6413 [-1.09, -0.228] | 0.07031 | 0/0 | 3/0 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/soft_cie | matched_new | R14/native_high | 8/8 | 3/5/0 | -0.2285 [-0.577, 0.026] | 0.7266 | 1/1 | 1/0 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | Fresnel_2005_original | 6/3 | 1/2/0 | -0.001742 [-0.00399, 0.000136] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | Fresnel_all | 6/3 | 1/2/0 | -0.001742 [-0.00399, 0.000136] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | Austria_conditions | 6/1 | 1/0/0 | 0.1206 | — | 3/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R13_R14 | 72/72 | 21/50/1 | -0.5794 [-0.817, -0.355] | 0.0007668 | 10/14 | 22/2 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R13 | 48/48 | 14/33/1 | -0.4863 [-0.776, -0.227] | 0.007943 | 8/8 | 14/2 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R13_R14/aperture_half | 24/24 | 6/18/0 | -0.688 [-1.08, -0.346] | 0.02266 | 1/2 | 9/0 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 16/39/1 | -0.4531 [-0.643, -0.274] | 0.002667 | 5/4 | 16/1 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R13/native_high_containing | 40/40 | 12/27/1 | -0.4603 [-0.706, -0.23] | 0.0237 | 4/3 | 12/1 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R13_R14/aperture_full | 48/48 | 15/32/1 | -0.5252 [-0.831, -0.226] | 0.01862 | 9/12 | 13/2 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R13_R14/contrast_low | 16/16 | 5/11/0 | -1.022 [-1.89, -0.212] | 0.2101 | 5/10 | 6/1 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R13/native_low | 8/8 | 2/6/0 | -0.6164 [-1.86, 0.494] | 0.2891 | 4/5 | 2/1 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R14 | 24/24 | 7/17/0 | -0.7656 [-1.2, -0.351] | 0.06391 | 2/6 | 8/0 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R14/native_low | 8/8 | 3/5/0 | -1.427 [-2.41, -0.35] | 0.7266 | 1/5 | 4/0 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R14/native_mixed | 8/8 | 1/7/0 | -0.6413 [-1.09, -0.228] | 0.07031 | 0/0 | 3/0 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/soft_cie | matched_new | R14/native_high | 8/8 | 3/5/0 | -0.2285 [-0.577, 0.026] | 0.7266 | 1/1 | 1/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | Fresnel_2005_original | 6/3 | 2/1/0 | 0.008557 [-0.00475, 0.0226] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | Fresnel_all | 6/3 | 2/1/0 | 0.008557 [-0.00475, 0.0226] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | Austria_conditions | 6/1 | 1/0/0 | 0.152 | — | 3/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R13_R14 | 72/72 | 44/28/0 | 0.1207 [0.0207, 0.237] | 0.07637 | 26/14 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R13 | 48/48 | 32/16/0 | 0.1874 [0.0542, 0.349] | 0.0293 | 18/8 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R13_R14/aperture_half | 24/24 | 16/8/0 | 0.06305 [-0.0464, 0.18] | 0.1516 | 6/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 35/21/0 | 0.1085 [0.0125, 0.209] | 0.08143 | 12/4 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R13/native_high_containing | 40/40 | 27/13/0 | 0.1555 [0.0397, 0.282] | 0.03848 | 10/3 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R13_R14/aperture_full | 48/48 | 28/20/0 | 0.1496 [0.0143, 0.315] | 0.3123 | 20/12 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R13_R14/contrast_low | 16/16 | 9/7/0 | 0.1636 [-0.05, 0.534] | 0.8036 | 14/10 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R13/native_low | 8/8 | 5/3/0 | 0.3473 [-0.0565, 1.07] | 0.7266 | 8/5 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R14 | 24/24 | 12/12/0 | -0.01265 [-0.128, 0.102] | 1 | 8/6 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R14/native_low | 8/8 | 4/4/0 | -0.0202 [-0.0896, 0.0485] | 1 | 6/5 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R14/native_mixed | 8/8 | 4/4/0 | -0.02577 [-0.169, 0.105] | 1 | 1/0 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | matched_new | R14/native_high | 8/8 | 4/4/0 | 0.008032 [-0.304, 0.317] | 1 | 1/1 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | Fresnel_2005_original | 6/3 | 0/0/3 | 0 [0, 0] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | Fresnel_all | 6/3 | 0/0/3 | 0 [0, 0] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | Austria_conditions | 6/1 | 0/0/1 | 0 | — | 3/3 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R13_R14 | 72/72 | 13/34/25 | -0.03193 [-0.111, 0.0572] | 0.003088 | 10/8 | 22/23 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R13 | 48/48 | 9/20/19 | -0.01285 [-0.117, 0.106] | 0.06143 | 8/6 | 14/15 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R13_R14/aperture_half | 24/24 | 3/7/14 | -0.02129 [-0.0442, -0.00284] | 0.3438 | 1/1 | 9/9 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 12/28/16 | -0.04741 [-0.121, 0.0239] | 0.01659 | 5/3 | 16/16 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R13/native_high_containing | 40/40 | 8/18/14 | -0.0357 [-0.109, 0.0332] | 0.07552 | 4/2 | 12/12 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R13_R14/aperture_full | 48/48 | 10/27/11 | -0.03725 [-0.16, 0.0974] | 0.007632 | 9/7 | 13/14 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R13_R14/contrast_low | 16/16 | 1/6/9 | 0.02226 [-0.231, 0.354] | 0.125 | 5/5 | 6/7 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R13/native_low | 8/8 | 1/2/5 | 0.1014 [-0.422, 0.746] | 1 | 4/4 | 2/3 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R14 | 24/24 | 4/14/6 | -0.07009 [-0.179, 0.0553] | 0.03088 | 2/2 | 8/8 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R14/native_low | 8/8 | 0/4/4 | -0.05692 [-0.132, -0.00905] | 0.125 | 1/1 | 4/4 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R14/native_mixed | 8/8 | 2/5/1 | -0.06019 [-0.311, 0.27] | 0.4531 | 0/0 | 3/3 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/adaptive_open | matched_new | R14/native_high | 8/8 | 2/5/1 | -0.09316 [-0.281, 0.107] | 0.4531 | 1/1 | 1/1 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | Fresnel_2005_original | 6/3 | 0/0/3 | 0 [0, 0] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | Fresnel_all | 6/3 | 0/0/3 | 0 [0, 0] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | Austria_conditions | 6/1 | 0/0/1 | 0 | — | 2/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R13_R14 | 72/72 | 13/34/25 | -0.03193 [-0.111, 0.0572] | 0.003088 | 10/8 | 22/23 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R13 | 48/48 | 9/20/19 | -0.01285 [-0.117, 0.106] | 0.06143 | 8/6 | 14/15 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R13_R14/aperture_half | 24/24 | 3/7/14 | -0.02129 [-0.0442, -0.00284] | 0.3438 | 1/1 | 9/9 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 12/28/16 | -0.04741 [-0.121, 0.0239] | 0.01659 | 5/3 | 16/16 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R13/native_high_containing | 40/40 | 8/18/14 | -0.0357 [-0.109, 0.0332] | 0.07552 | 4/2 | 12/12 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R13_R14/aperture_full | 48/48 | 10/27/11 | -0.03725 [-0.16, 0.0974] | 0.007632 | 9/7 | 13/14 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R13_R14/contrast_low | 16/16 | 1/6/9 | 0.02226 [-0.231, 0.354] | 0.125 | 5/5 | 6/7 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R13/native_low | 8/8 | 1/2/5 | 0.1014 [-0.422, 0.746] | 1 | 4/4 | 2/3 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R14 | 24/24 | 4/14/6 | -0.07009 [-0.179, 0.0553] | 0.03088 | 2/2 | 8/8 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R14/native_low | 8/8 | 0/4/4 | -0.05692 [-0.132, -0.00905] | 0.125 | 1/1 | 4/4 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R14/native_mixed | 8/8 | 2/5/1 | -0.06019 [-0.311, 0.27] | 0.4531 | 0/0 | 3/3 |
| cuda_graph/fp32/300/50/10.0 | fixed_guard/vl_10 | matched_new | R14/native_high | 8/8 | 2/5/1 | -0.09316 [-0.281, 0.107] | 0.4531 | 1/1 | 1/1 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | Fresnel_2005_original | 6/3 | 1/2/0 | 0.1741 [-0.00707, 0.53] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | Fresnel_all | 6/3 | 1/2/0 | 0.1741 [-0.00707, 0.53] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | Austria_conditions | 6/1 | 1/0/0 | 0.05712 | — | 3/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R13_R14 | 72/72 | 0/0/72 | 0 [0, 0] | 1 | 10/10 | 22/22 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R13 | 48/48 | 0/0/48 | 0 [0, 0] | 1 | 8/8 | 14/14 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R13_R14/aperture_half | 24/24 | 0/0/24 | 0 [0, 0] | 1 | 1/1 | 9/9 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 0/0/56 | 0 [0, 0] | 1 | 5/5 | 16/16 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R13/native_high_containing | 40/40 | 0/0/40 | 0 [0, 0] | 1 | 4/4 | 12/12 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R13_R14/aperture_full | 48/48 | 0/0/48 | 0 [0, 0] | 1 | 9/9 | 13/13 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R13_R14/contrast_low | 16/16 | 0/0/16 | 0 [0, 0] | 1 | 5/5 | 6/6 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R13/native_low | 8/8 | 0/0/8 | 0 [0, 0] | 1 | 4/4 | 2/2 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R14 | 24/24 | 0/0/24 | 0 [0, 0] | 1 | 2/2 | 8/8 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R14/native_low | 8/8 | 0/0/8 | 0 [0, 0] | 1 | 1/1 | 4/4 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R14/native_mixed | 8/8 | 0/0/8 | 0 [0, 0] | 1 | 0/0 | 3/3 |
| cuda_graph/fp32/300/50/10.0 | avl_cie/fixed_guard | matched_new | R14/native_high | 8/8 | 0/0/8 | 0 [0, 0] | 1 | 1/1 | 1/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | Fresnel_2005_original | 6/3 | 2/1/0 | 0.0103 [-0.00488, 0.024] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | Fresnel_all | 6/3 | 2/1/0 | 0.0103 [-0.00488, 0.024] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | Austria_conditions | 6/1 | 1/0/0 | 0.03132 | — | 3/3 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R13_R14 | 72/72 | 54/18/0 | 0.7002 [0.466, 0.94] | 2.569e-05 | 26/10 | 0/22 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R13 | 48/48 | 37/11/0 | 0.6738 [0.408, 0.957] | 0.0002222 | 18/8 | 0/14 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R13_R14/aperture_half | 24/24 | 19/5/0 | 0.751 [0.369, 1.15] | 0.006611 | 6/1 | 0/9 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R13_R14/contrast_high_or_mixed | 56/56 | 41/15/0 | 0.5616 [0.34, 0.782] | 0.0006856 | 12/5 | 0/16 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R13/native_high_containing | 40/40 | 31/9/0 | 0.6158 [0.345, 0.89] | 0.0006795 | 10/4 | 0/12 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R13_R14/aperture_full | 48/48 | 35/13/0 | 0.6748 [0.377, 0.977] | 0.002088 | 20/9 | 0/13 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R13_R14/contrast_low | 16/16 | 13/3/0 | 1.185 [0.53, 1.92] | 0.02127 | 14/5 | 0/6 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R13/native_low | 8/8 | 6/2/0 | 0.9638 [0.0892, 2.02] | 0.2891 | 8/4 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R14 | 24/24 | 17/7/0 | 0.7529 [0.304, 1.21] | 0.06391 | 8/2 | 0/8 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R14/native_low | 8/8 | 7/1/0 | 1.407 [0.402, 2.37] | 0.07031 | 6/1 | 0/4 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R14/native_mixed | 8/8 | 5/3/0 | 0.6155 [0.098, 1.17] | 0.7266 | 1/0 | 0/3 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/avl_cie | matched_new | R14/native_high | 8/8 | 5/3/0 | 0.2365 [-0.229, 0.819] | 0.7266 | 1/1 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | Fresnel_2005_original | 6/3 | 2/1/0 | 0.008167 [-0.0047, 0.0214] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | Fresnel_all | 6/3 | 2/1/0 | 0.008167 [-0.0047, 0.0214] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | Austria_conditions | 6/1 | 1/0/0 | 0.1489 | — | 3/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R13_R14 | 72/72 | 44/28/0 | 0.1201 [0.0198, 0.236] | 0.07637 | 26/14 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R13 | 48/48 | 32/16/0 | 0.1864 [0.0527, 0.347] | 0.0293 | 18/8 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R13_R14/aperture_half | 24/24 | 16/8/0 | 0.06243 [-0.0471, 0.18] | 0.1516 | 6/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R13_R14/contrast_high_or_mixed | 56/56 | 35/21/0 | 0.1077 [0.0117, 0.209] | 0.08143 | 12/4 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R13/native_high_containing | 40/40 | 27/13/0 | 0.1543 [0.0388, 0.281] | 0.03848 | 10/3 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R13_R14/aperture_full | 48/48 | 28/20/0 | 0.1489 [0.0136, 0.314] | 0.3123 | 20/12 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R13_R14/contrast_low | 16/16 | 9/7/0 | 0.1633 [-0.0501, 0.533] | 0.8036 | 14/10 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R13/native_low | 8/8 | 5/3/0 | 0.3469 [-0.0565, 1.07] | 0.7266 | 8/5 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R14 | 24/24 | 12/12/0 | -0.01248 [-0.128, 0.102] | 1 | 8/6 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R14/native_low | 8/8 | 4/4/0 | -0.02018 [-0.0895, 0.0485] | 1 | 6/5 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R14/native_mixed | 8/8 | 4/4/0 | -0.02608 [-0.169, 0.104] | 1 | 1/0 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/soft_cie | cross_backend_archive | R14/native_high | 8/8 | 4/4/0 | 0.008817 [-0.302, 0.318] | 1 | 1/1 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | Fresnel_2005_original | 6/3 | 2/1/0 | 0.09618 [-0.00514, 0.287] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | Fresnel_all | 6/3 | 2/1/0 | 0.09618 [-0.00514, 0.287] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | Austria_conditions | 6/1 | 1/0/0 | 0.1406 | — | 3/1 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R13_R14 | 72/72 | 42/30/0 | 0.1585 [0.0316, 0.301] | 0.1945 | 26/17 | 0/7 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R13 | 48/48 | 29/19/0 | 0.1867 [0.0314, 0.359] | 0.1934 | 18/11 | 0/4 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R13_R14/aperture_half | 24/24 | 15/9/0 | 0.07135 [-0.0945, 0.246] | 0.3075 | 6/3 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R13_R14/contrast_high_or_mixed | 56/56 | 33/23/0 | 0.1571 [0.0113, 0.307] | 0.2288 | 12/6 | 0/6 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R13/native_high_containing | 40/40 | 24/16/0 | 0.1544 [0.00501, 0.315] | 0.2682 | 10/5 | 0/3 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R13_R14/aperture_full | 48/48 | 27/21/0 | 0.202 [0.0274, 0.399] | 0.4709 | 20/14 | 0/6 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R13_R14/contrast_low | 16/16 | 9/7/0 | 0.1631 [-0.0507, 0.532] | 0.8036 | 14/11 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R13/native_low | 8/8 | 5/3/0 | 0.3479 [-0.0551, 1.07] | 0.7266 | 8/6 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R14 | 24/24 | 13/11/0 | 0.102 [-0.119, 0.351] | 0.8388 | 8/6 | 0/3 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R14/native_low | 8/8 | 4/4/0 | -0.02167 [-0.0923, 0.0479] | 1 | 6/5 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R14/native_mixed | 8/8 | 4/4/0 | 0.1452 [-0.313, 0.688] | 1 | 1/1 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_03 | cross_backend_archive | R14/native_high | 8/8 | 5/3/0 | 0.1826 [-0.24, 0.688] | 0.7266 | 1/0 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | Fresnel_2005_original | 6/3 | 2/1/0 | 0.1848 [-0.00534, 0.554] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | Fresnel_all | 6/3 | 2/1/0 | 0.1848 [-0.00534, 0.554] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | Austria_conditions | 6/1 | 1/0/0 | 0.09021 | — | 3/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R13_R14 | 72/72 | 51/21/0 | 0.6677 [0.432, 0.899] | 0.000535 | 26/8 | 0/23 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R13 | 48/48 | 35/13/0 | 0.6612 [0.393, 0.932] | 0.002088 | 18/6 | 0/15 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R13_R14/aperture_half | 24/24 | 19/5/0 | 0.7296 [0.35, 1.13] | 0.006611 | 6/1 | 0/9 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R13_R14/contrast_high_or_mixed | 56/56 | 38/18/0 | 0.5131 [0.288, 0.742] | 0.01045 | 12/3 | 0/16 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R13/native_high_containing | 40/40 | 29/11/0 | 0.5799 [0.31, 0.85] | 0.006427 | 10/2 | 0/12 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R13_R14/aperture_full | 48/48 | 32/16/0 | 0.6368 [0.344, 0.941] | 0.0293 | 20/7 | 0/14 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R13_R14/contrast_low | 16/16 | 13/3/0 | 1.209 [0.559, 1.88] | 0.02127 | 14/5 | 0/7 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R13/native_low | 8/8 | 6/2/0 | 1.068 [0.321, 2.09] | 0.2891 | 8/4 | 0/3 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R14 | 24/24 | 16/8/0 | 0.6807 [0.209, 1.15] | 0.1516 | 8/2 | 0/8 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R14/native_low | 8/8 | 7/1/0 | 1.35 [0.389, 2.29] | 0.07031 | 6/1 | 0/4 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R14/native_mixed | 8/8 | 5/3/0 | 0.548 [-0.0904, 1.24] | 0.7266 | 1/0 | 0/3 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/vl_10 | cross_backend_archive | R14/native_high | 8/8 | 4/4/0 | 0.1444 [-0.351, 0.726] | 1 | 1/1 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | Fresnel_2005_original | 6/3 | 2/1/0 | 0.002428 [-0.00634, 0.00715] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | Fresnel_all | 6/3 | 2/1/0 | 0.002428 [-0.00634, 0.00715] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | Austria_conditions | 6/1 | 1/0/0 | 0.1803 | — | 3/1 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R13_R14 | 72/72 | 43/29/0 | 0.3751 [0.212, 0.549] | 0.1249 | 26/15 | 0/15 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R13 | 48/48 | 29/19/0 | 0.386 [0.199, 0.59] | 0.1934 | 18/9 | 0/10 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R13_R14/aperture_half | 24/24 | 16/8/0 | 0.5519 [0.271, 0.848] | 0.1516 | 6/3 | 0/7 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R13_R14/contrast_high_or_mixed | 56/56 | 36/20/0 | 0.4576 [0.259, 0.656] | 0.04405 | 12/3 | 0/14 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R13/native_high_containing | 40/40 | 26/14/0 | 0.4721 [0.256, 0.709] | 0.08069 | 10/2 | 0/10 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R13_R14/aperture_full | 48/48 | 27/21/0 | 0.2867 [0.0983, 0.489] | 0.4709 | 20/12 | 0/8 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R13_R14/contrast_low | 16/16 | 7/9/0 | 0.08654 [-0.0641, 0.348] | 0.8036 | 14/12 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R13/native_low | 8/8 | 3/5/0 | -0.04438 [-0.105, 0.0142] | 0.7266 | 8/7 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R14 | 24/24 | 14/10/0 | 0.3534 [0.0566, 0.687] | 0.5413 | 8/6 | 0/5 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R14/native_low | 8/8 | 4/4/0 | 0.2175 [-0.0548, 0.708] | 1 | 6/5 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R14/native_mixed | 8/8 | 5/3/0 | 0.4445 [-0.173, 1.11] | 0.7266 | 1/1 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/hard_cie | cross_backend_archive | R14/native_high | 8/8 | 5/3/0 | 0.3982 [-0.045, 0.906] | 0.7266 | 1/0 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | Fresnel_2005_original | 6/3 | 3/0/0 | 0.2876 [0.022, 0.606] | 0.25 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | Fresnel_all | 6/3 | 3/0/0 | 0.2876 [0.022, 0.606] | 0.25 | — | — |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | Austria_conditions | 6/1 | 1/0/0 | 0.0677 | — | 3/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R13_R14 | 72/72 | 39/33/0 | 0.4903 [0.26, 0.73] | 0.556 | 26/24 | 0/22 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R13 | 48/48 | 27/21/0 | 0.5482 [0.257, 0.849] | 0.4709 | 18/14 | 0/16 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R13_R14/aperture_half | 24/24 | 14/10/0 | 0.6227 [0.237, 1.03] | 0.5413 | 6/5 | 0/9 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R13_R14/contrast_high_or_mixed | 56/56 | 30/26/0 | 0.4401 [0.182, 0.7] | 0.6889 | 12/15 | 0/18 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R13/native_high_containing | 40/40 | 22/18/0 | 0.4997 [0.19, 0.806] | 0.6358 | 10/9 | 0/14 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R13_R14/aperture_full | 48/48 | 25/23/0 | 0.4241 [0.138, 0.74] | 0.8854 | 20/19 | 0/13 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R13_R14/contrast_low | 16/16 | 9/7/0 | 0.666 [0.124, 1.32] | 0.8036 | 14/9 | 0/4 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R13/native_low | 8/8 | 5/3/0 | 0.7908 [-0.0498, 1.91] | 0.7266 | 8/5 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R14 | 24/24 | 12/12/0 | 0.3744 [-0.0188, 0.796] | 1 | 8/10 | 0/6 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R14/native_low | 8/8 | 4/4/0 | 0.5412 [-0.0366, 1.31] | 1 | 6/4 | 0/2 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R14/native_mixed | 8/8 | 4/4/0 | 0.5368 [-0.195, 1.35] | 1 | 1/2 | 0/3 |
| cuda_graph/fp32/300/50/10.0 | avl_repaired/d2_cont | cross_backend_archive | R14/native_high | 8/8 | 4/4/0 | 0.04514 [-0.449, 0.637] | 1 | 1/4 | 0/1 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | Fresnel_2005_original | 6/3 | 1/2/0 | -0.0003905 [-0.00116, 4.62e-05] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | Fresnel_all | 6/3 | 1/2/0 | -0.0003905 [-0.00116, 4.62e-05] | 1 | — | — |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | Austria_conditions | 6/1 | 0/1/0 | -0.003046 | — | 2/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R13_R14 | 72/72 | 31/41/0 | -0.0006597 [-0.00154, 6.45e-05] | 0.2888 | 14/14 | 2/2 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R13 | 48/48 | 17/31/0 | -0.001072 [-0.00236, -3.04e-05] | 0.05946 | 8/8 | 2/2 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R13_R14/aperture_half | 24/24 | 8/16/0 | -0.000621 [-0.00201, 0.000291] | 0.1516 | 2/2 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R13_R14/contrast_high_or_mixed | 56/56 | 24/32/0 | -0.0007824 [-0.00189, 0.00013] | 0.3497 | 4/4 | 1/1 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R13/native_high_containing | 40/40 | 14/26/0 | -0.001191 [-0.00277, 1.95e-05] | 0.08069 | 3/3 | 1/1 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R13_R14/aperture_full | 48/48 | 23/25/0 | -0.000679 [-0.00187, 0.000238] | 0.8854 | 12/12 | 2/2 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R13_R14/contrast_low | 16/16 | 7/9/0 | -0.00023 [-0.000668, 8.34e-05] | 0.8036 | 10/10 | 1/1 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R13/native_low | 8/8 | 3/5/0 | -0.0004769 [-0.00123, 2.12e-05] | 0.7266 | 5/5 | 1/1 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R14 | 24/24 | 14/10/0 | 0.0001646 [-0.000384, 0.000755] | 0.5413 | 6/6 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R14/native_low | 8/8 | 4/4/0 | 1.695e-05 [-0.00025, 0.000274] | 1 | 5/5 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R14/native_mixed | 8/8 | 6/2/0 | -0.0003085 [-0.00135, 0.000296] | 0.2891 | 0/0 | 0/0 |
| cuda_graph/fp32/300/50/10.0 | soft_cie/soft_cie | cross_backend_archive | R14/native_high | 8/8 | 4/4/0 | 0.0007854 [-0.000395, 0.00213] | 1 | 1/1 | 0/0 |

## 同日程保护消融

改善与恶化分别列出。误差方向比较使用原训练复场，以及合成材料全图或实物未见源误差。

| 候选／无保护对照 | 组 | 子集 | 观测／材料 | 高质量新增／丢失 | 失控避免／新增 | 训练误差降且目标误差升 |
|---|---|---|---:|---:|---:|---:|
| avl_cie/adaptive_open | Fresnel_2005_original | not_triggered | 6/3 | — | — | 0 |
| avl_cie/adaptive_open | Fresnel_all | not_triggered | 6/3 | — | — | 0 |
| avl_cie/adaptive_open | Austria_conditions | not_triggered | 6/1 | 0/0 | 0/0 | 0 |
| avl_cie/adaptive_open | R13_R14 | triggered | 48/48 | 2/0 | 2/1 | 18 |
| avl_cie/adaptive_open | R13_R14 | not_triggered | 24/24 | 0/0 | 0/0 | 0 |
| avl_cie/adaptive_open | R13 | triggered | 30/30 | 2/0 | 2/1 | 12 |
| avl_cie/adaptive_open | R13 | not_triggered | 18/18 | 0/0 | 0/0 | 0 |
| avl_cie/adaptive_open | R14 | triggered | 18/18 | 0/0 | 0/0 | 6 |
| avl_cie/adaptive_open | R14 | not_triggered | 6/6 | 0/0 | 0/0 | 0 |
| fixed_guard/vl_10 | Fresnel_2005_original | not_triggered | 6/3 | — | — | 0 |
| fixed_guard/vl_10 | Fresnel_all | not_triggered | 6/3 | — | — | 0 |
| fixed_guard/vl_10 | Austria_conditions | not_triggered | 6/1 | 0/0 | 0/0 | 0 |
| fixed_guard/vl_10 | R13_R14 | triggered | 48/48 | 2/0 | 2/1 | 18 |
| fixed_guard/vl_10 | R13_R14 | not_triggered | 24/24 | 0/0 | 0/0 | 0 |
| fixed_guard/vl_10 | R13 | triggered | 30/30 | 2/0 | 2/1 | 12 |
| fixed_guard/vl_10 | R13 | not_triggered | 18/18 | 0/0 | 0/0 | 0 |
| fixed_guard/vl_10 | R14 | triggered | 18/18 | 0/0 | 0/0 | 6 |
| fixed_guard/vl_10 | R14 | not_triggered | 6/6 | 0/0 | 0/0 | 0 |
