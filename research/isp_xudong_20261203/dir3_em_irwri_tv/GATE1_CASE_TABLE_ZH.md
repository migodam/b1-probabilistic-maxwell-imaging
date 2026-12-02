# Gate-1 逐案原频 VIE 评分

表中“最强经典 / IR-WRI”前项按指标取本次合法四臂最小值。DBIM 为 DBIM+TV，Soft 为 Soft-Visible CIE，Hard 为 Hard-CIE，MR 为有盒 MR-CSI。晋级另按用户指定的 DBIM、Soft、MR 三臂重算，机器账保留原值。复场为相对 L2。表内端点均按训练 VIE 在截止前选定。

## 合成材料

| 观测 | 全图材料 L2 | 原频双未见 | IR-WRI 内部 RMS | IR-WRI 背景 RMS | IR-WRI 支撑 IoU |
|---|---:|---:|---:|---:|---:|
| [2.5λ 认证闭壳 · 固定损耗](gate1/scoring/figures/tm01__d2p5__a360__n10.png) | 1.016 DBIM / 1.012 | 0.528 Hard / 0.954 | 1.997 | 0.006 | 0.000 |
| [2.5λ 认证闭壳 · 无损](gate1/scoring/figures/tm01__d2p5__a360__n10__dir3_lossless.png) | 1.016 DBIM / 1.001 | 0.523 Hard / 0.991 | 1.997 | 0.006 | 0.000 |
| [Austria εr=7 · 满环](gate1/scoring/figures/austria_eps7_400MHz__full_fold.png) | 0.846 Hard / 0.938 | 0.593 MR / 0.801 | 4.919 | 0.176 | 0.000 |
| [Austria εr=7 · 180°](gate1/scoring/figures/austria_eps7_400MHz__half_fold.png) | 0.878 Hard / 0.932 | 0.432 DBIM / 0.706 | 4.881 | 0.234 | 0.000 |
| [分离强弱柱 · 阳性](gate1/scoring/figures/strong_weak__full.png) | 0.755 MR / 0.806 | 0.163 DBIM / 0.363 | 3.732 | 0.039 | 0.865 |
| [分离强弱柱 · 阴性](gate1/scoring/figures/strong_weak_null__full.png) | 0.756 MR / 0.800 | 0.168 DBIM / 0.327 | 3.873 | 0.028 | 0.875 |
| [闭壳弱核 · 阳性](gate1/scoring/figures/closed_shell__full.png) | 1.000 DBIM / 1.000 | 1.000 DBIM / 1.000 | 4.060 | 0.000 | 0.000 |
| [纯壳 · 阴性](gate1/scoring/figures/closed_shell_null__full.png) | 1.000 DBIM / 1.000 | 1.000 DBIM / 1.000 | 4.190 | 0.000 | 0.000 |

## Fresnel 实物三折

| 观测 | 未见源 | 未见收 | 双未见 |
|---|---:|---:|---:|
| [2001 单柱 2 GHz](gate1/scoring/figures/fresnel_2001_dielTM_dec8f_2GHz__interleaved.png) | 0.084 DBIM / 0.231 | 0.099 DBIM / 0.244 | 0.147 Hard / 0.320 |
| [2001 双柱 2 GHz](gate1/scoring/figures/fresnel_2001_twodielTM_8f_2GHz__interleaved.png) | 0.084 DBIM / 0.256 | 0.088 DBIM / 0.276 | 0.173 Hard / 0.379 |
| [2005 Int 6 GHz](gate1/scoring/figures/fresnel_2005_FoamDielIntTM_6GHz__interleaved.png) | 0.465 Hard / 0.716 | 0.134 DBIM / 0.635 | 0.690 Hard / 0.969 |
| [2005 Ext 8 GHz](gate1/scoring/figures/fresnel_2005_FoamDielExtTM_8GHz__interleaved.png) | 0.709 DBIM / 0.823 | 0.357 DBIM / 0.655 | 1.003 Soft / 0.962 |
| [2005 Twin 2+4 GHz](gate1/scoring/figures/fresnel_2005_FoamTwinDielTM__joint_2_4GHz_r01.png) | 0.059 DBIM / 0.253 | 0.055 DBIM / 0.220 | 0.061 DBIM / 0.247 |
| [2005 Int 2+4 GHz](gate1/scoring/figures/fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01.png) | 0.071 DBIM / 0.125 | 0.039 DBIM / 0.094 | 0.066 DBIM / 0.124 |

## 独立空间见证

| 条件 | 选点原频 Φ | 认证顶点 Φ | 空腔填充率 | 空腔 IoU | 阳性保真幅 | 阴性／名义阳性 |
|---|---:|---:|---:|---:|---:|---:|
| 2.5λ 认证闭壳 · 固定损耗 | 0.45473 | 0.44952 | 0.022 | 0.000 | — | — |
| 2.5λ 认证闭壳 · 无损 | 0.49094 | 0.45135 | 0.022 | 0.000 | — | — |
| 分离强弱柱 · 阳性 | 0.06609 | — | — | — | 0.159 | — |
| 分离强弱柱 · 阴性 | 0.05753 | — | — | — | — | 0.013 |
| 闭壳弱核 · 阳性 | 0.50000 | — | 0.000 | 0.000 | 0.000 | — |
| 纯壳 · 阴性 | 0.50000 | — | 0.000 | 0.000 | — | 0.000 |

## 相同截止时间的敏感性复放

各列为材料 L2／原 VIE 双未见。实物只列双未见。

| 条件 | 原臂 | 空气校准 | 延长迭代 |
|---|---:|---:|---:|
| 2.5λ 认证闭壳 · 无损 | 1.001 / 0.991 | 1.000 / 1.000 | 1.000 / 1.000 |
| Austria εr=7 · 满环 | 0.938 / 0.801 | 0.928 / 0.848 | 0.925 / 0.808 |
| Austria εr=7 · 180° | 0.932 / 0.706 | 0.940 / 0.730 | 0.936 / 0.744 |
| 闭壳弱核 · 阳性 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 纯壳 · 阴性 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 2001 单柱 2 GHz | 0.320 | 0.317 | 0.319 |
| 2005 Int 2+4 GHz | 0.124 | 0.137 | 0.246 |

## 大电尺寸探针

每臂 75 秒。多频折将各频复数能量合并。成绩另逐频保留。

| 观测 | 材料 L2（DBIM / IR） | 双未见（DBIM / IR） | 末频双未见（DBIM / IR） |
|---|---:|---:|---:|
| [0014 内凹腔 · 单频 4λ](gate1_probes/scoring/figures/part2_main_0014__6l__probe_4.png) | 0.989 DBIM / 0.982 | 0.867 DBIM / 0.975 | 0.867 / 0.975 |
| [0012 多环 · 单频 6λ](gate1_probes/scoring/figures/part2_main_0012__6l__probe_6.png) | 0.976 DBIM / 0.981 | 0.908 DBIM / 0.961 | 0.908 / 0.961 |
| [0012 多环 · 1→3→6λ](gate1_probes/scoring/figures/part2_main_0012__6l__probe_1_3_6.png) | 1.000 DBIM / 1.000 | 1.000 DBIM / 1.000 | 1.000 / 1.000 |

[全部逐案及逐频原始 CSV](gate1/scoring/metrics.csv) · [候选选点核验](gate1/scoring/coverage.csv) · [计费](COST_LEDGER.json)
