# Gate-1 逐案复场与材料误差

数值三元组依次为经典三臂逐指标最小误差／直接 Rytov／Phase-Flow。经典最优臂可随指标变化。所有读数来自付费原频候选的独立回代。双未见同时留出发射和接收。每个配对频段、孔径和损耗律沿用其母对象。

达到材料与双未见端口同时改善至少 10% 的独立组数为 **0**。

## 认证闭壳与 Austria

|观测|状态|材料 L2|训练复场|未见源|未见收|双未见|
|---|---|---:|---:|---:|---:|---:|
|[tm01__d2p5__a360__n10](gate1/scoring/figures/tm01__d2p5__a360__n10.png)|合格|1.016 / 1.000 / 1.016|0.562 / 1.000 / 0.948|0.555 / 1.000 / 0.948|0.555 / 1.000 / 0.948|0.568 / 1.000 / 0.949|
|[tm01__d2p5__a360__n10__dir3_lossless](gate1/scoring/figures/tm01__d2p5__a360__n10__dir3_lossless.png)|合格|1.016 / 1.000 / 1.016|0.668 / 1.000 / 0.950|0.663 / 1.000 / 0.950|0.663 / 1.000 / 0.950|0.672 / 1.000 / 0.950|
|[austria_eps4_400MHz__full_fold](gate1/scoring/figures/austria_eps4_400MHz__full_fold.png)|上界诊断|0.807 / 0.961 / 1.008|0.532 / 0.707 / 0.529|0.683 / 0.855 / 0.672|0.520 / 0.689 / 0.516|0.651 / 0.870 / 0.691|
|[austria_eps4_400MHz__half_fold](gate1/scoring/figures/austria_eps4_400MHz__half_fold.png)|上界诊断|0.823 / 0.967 / 1.046|0.423 / 0.639 / 0.398|0.893 / 1.245 / 0.946|0.985 / 1.512 / 1.405|0.441 / 0.658 / 0.409|
|[austria_eps7_400MHz__full_fold](gate1/scoring/figures/austria_eps7_400MHz__full_fold.png)|合格|0.846 / 0.921 / 0.988|0.597 / 0.727 / 0.592|0.646 / 0.746 / 0.693|0.590 / 0.747 / 0.626|0.617 / 0.749 / 0.677|
|[austria_eps7_400MHz__half_fold](gate1/scoring/figures/austria_eps7_400MHz__half_fold.png)|合格|0.878 / 0.917 / 0.980|0.418 / 0.658 / 0.365|1.027 / 1.057 / 1.023|0.862 / 1.114 / 1.107|0.432 / 0.667 / 0.374|

## 弱目标阳性与阴性

|观测|状态|材料 L2|训练复场|未见源|未见收|双未见|
|---|---|---:|---:|---:|---:|---:|
|[strong_weak__full](gate1/scoring/figures/strong_weak__full.png)|合格|0.777 / 0.904 / 0.828|0.186 / 0.649 / 0.186|0.164 / 0.635 / 0.165|0.153 / 0.643 / 0.152|0.163 / 0.636 / 0.164|
|[strong_weak_null__full](gate1/scoring/figures/strong_weak_null__full.png)|合格|0.778 / 0.802 / 0.832|0.194 / 0.506 / 0.194|0.168 / 0.490 / 0.168|0.163 / 0.496 / 0.163|0.168 / 0.490 / 0.168|
|[closed_shell__full](gate1/scoring/figures/closed_shell__full.png)|合格|1.000 / 1.000 / 1.000|1.000 / 1.000 / 1.000|1.000 / 1.000 / 1.000|1.000 / 1.000 / 1.000|1.000 / 1.000 / 1.000|
|[closed_shell_null__full](gate1/scoring/figures/closed_shell_null__full.png)|合格|1.000 / 1.000 / 1.000|1.000 / 1.000 / 1.000|1.000 / 1.000 / 1.000|1.000 / 1.000 / 1.000|1.000 / 1.000 / 1.000|

## Institut Fresnel 实测

|观测|状态|材料 L2|训练复场|未见源|未见收|双未见|
|---|---|---:|---:|---:|---:|---:|
|[fresnel_2001_dielTM_dec8f_2GHz__interleaved](gate1/scoring/figures/fresnel_2001_dielTM_dec8f_2GHz__interleaved.png)|零边诊断|实测|0.086 / 0.095 / 0.086|0.084 / 0.099 / 0.084|0.099 / 0.104 / 0.099|0.147 / 0.187 / 0.168|
|[fresnel_2001_twodielTM_8f_2GHz__interleaved](gate1/scoring/figures/fresnel_2001_twodielTM_8f_2GHz__interleaved.png)|零边诊断|实测|0.091 / 0.098 / 0.091|0.084 / 0.089 / 0.084|0.088 / 0.090 / 0.087|0.173 / 0.201 / 0.199|
|[fresnel_2005_FoamDielIntTM_6GHz__interleaved](gate1/scoring/figures/fresnel_2005_FoamDielIntTM_6GHz__interleaved.png)|零边诊断|实测|0.048 / 1.000 / 0.069|0.465 / 1.000 / 1.594|0.134 / 1.000 / 0.628|0.690 / 1.000 / 1.959|
|[fresnel_2005_FoamDielExtTM_8GHz__interleaved](gate1/scoring/figures/fresnel_2005_FoamDielExtTM_8GHz__interleaved.png)|零边诊断|实测|0.161 / 1.000 / 0.615|0.709 / 1.000 / 1.287|0.357 / 1.000 / 0.780|1.003 / 1.000 / 5.414|
|[fresnel_2005_FoamTwinDielTM__joint_2_4GHz_r01](gate1/scoring/figures/fresnel_2005_FoamTwinDielTM__joint_2_4GHz_r01.png)|合格|实测|0.055 / 1.000 / 0.054|0.059 / 1.000 / 0.058|0.055 / 1.000 / 0.054|0.061 / 1.000 / 0.060|
|[fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01](gate1/scoring/figures/fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01.png)|合格|实测|0.041 / 1.000 / 0.041|0.071 / 1.000 / 0.071|0.039 / 1.000 / 0.039|0.066 / 1.000 / 0.066|

## Part 2 的 6λ／96² 双频跳频

|观测|状态|材料 L2|训练复场|未见源|未见收|双未见|
|---|---|---:|---:|---:|---:|---:|
|[part2_main_0012__6l](gate1/part2/scoring/figures/part2_main_0012__6l.png)|合格|0.578 / 0.954 / 0.952|0.892 / 0.839 / 0.907|0.832 / 0.897 / 0.936|0.891 / 0.883 / 0.942|0.687 / 0.983 / 1.003|
|[part2_main_0013__6l](gate1/part2/scoring/figures/part2_main_0013__6l.png)|合格|0.943 / 0.974 / 0.964|0.941 / 0.907 / 0.921|0.946 / 0.927 / 0.941|0.935 / 0.919 / 0.932|0.943 / 0.946 / 0.959|
|[part2_main_0014__6l](gate1/part2/scoring/figures/part2_main_0014__6l.png)|合格|0.895 / 0.980 / 0.975|0.881 / 0.855 / 0.926|0.901 / 0.886 / 0.945|0.900 / 0.884 / 0.933|0.929 / 0.942 / 0.971|
|[part2_main_0015__6l](gate1/part2/scoring/figures/part2_main_0015__6l.png)|合格|0.868 / 0.993 / 0.977|0.895 / 0.951 / 0.887|0.863 / 0.965 / 0.899|0.904 / 0.959 / 0.939|0.869 / 0.964 / 0.946|

[四个判据的程序表](GATE1_COMPARISON.json) · [既有视图逐频与区域](gate1/scoring/metrics.csv) · [Part 2 逐频与区域](gate1/part2/scoring/metrics.csv) · [留出定义与复现](REPRODUCE_ZH.md)
