# 同色标重建与解析吸引盆

每行在相同物理坐标和对比盒内显示，各页带统一色标。合成材料同图显示冻结真值。实物图显示重建材料，真值栏标识为实测。每行按原始末材或截止前的原频入选材料标记。

## 开放域和吸引盆

![开放域相对端口差和 CPU 秒](gate0_forward/forward_audit.png)

- 双层平板 · [墙钟](basin/slab/basin_wall.png) · [CPU](basin/slab/basin_cpu.png) · [误差与审计](basin/slab/audit_tradeoff.png) · [同色标材料](basin/slab/material_examples.png)
- 同心圆柱 · [墙钟](basin/cylinder/basin_wall.png) · [CPU](basin/cylinder/basin_cpu.png) · [误差与审计](basin/cylinder/audit_tradeoff.png) · [同色标材料](basin/cylinder/material_examples.png)

## 已冻结的合成条件

- 2.5λ 认证闭壳 · [固定损耗](gate1/scoring/figures/tm01__d2p5__a360__n10.png) · [无损](gate1/scoring/figures/tm01__d2p5__a360__n10__dir3_lossless.png)
- Austria εr=7 · [满环](gate1/scoring/figures/austria_eps7_400MHz__full_fold.png) · [180°](gate1/scoring/figures/austria_eps7_400MHz__half_fold.png)
- 分离强弱柱 · [阳性](gate1/scoring/figures/strong_weak__full.png) · [阴性](gate1/scoring/figures/strong_weak_null__full.png)
- 闭壳弱核 · [阳性](gate1/scoring/figures/closed_shell__full.png) · [纯壳阴性](gate1/scoring/figures/closed_shell_null__full.png)

![认证无损闭壳的原始末材与原 VIE 入选材料](gate1/scoring/figures/tm01__d2p5__a360__n10__dir3_lossless.png)

## 官方 Fresnel 暗室

- 2001 2 GHz · [单柱](gate1/scoring/figures/fresnel_2001_dielTM_dec8f_2GHz__interleaved.png) · [双柱](gate1/scoring/figures/fresnel_2001_twodielTM_8f_2GHz__interleaved.png)
- 2005 2+4 GHz · [Twin](gate1/scoring/figures/fresnel_2005_FoamTwinDielTM__joint_2_4GHz_r01.png) · [Int](gate1/scoring/figures/fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01.png)
- 2005 高频 · [Int 6 GHz](gate1/scoring/figures/fresnel_2005_FoamDielIntTM_6GHz__interleaved.png) · [Ext 8 GHz](gate1/scoring/figures/fresnel_2005_FoamDielExtTM_8GHz__interleaved.png)

## 探针与敏感性

- Part 2 · [0014 单频 4λ](gate1_probes/scoring/figures/part2_main_0014__6l__probe_4.png) · [0012 单频 6λ](gate1_probes/scoring/figures/part2_main_0012__6l__probe_6.png) · [0012 1→3→6λ](gate1_probes/scoring/figures/part2_main_0012__6l__probe_1_3_6.png)
- 空气校准／延长外步 · [认证无损闭壳](gate1_diagnostic/scoring/figures/tm01__d2p5__a360__n10__dir3_lossless.png) · [Austria 满环](gate1_diagnostic/scoring/figures/austria_eps7_400MHz__full_fold.png) · [Austria 180°](gate1_diagnostic/scoring/figures/austria_eps7_400MHz__half_fold.png)
- 空气校准／延长外步 · [闭壳弱核阳性](gate1_diagnostic/scoring/figures/closed_shell__full.png) · [阴性](gate1_diagnostic/scoring/figures/closed_shell_null__full.png) · [2001 单柱](gate1_diagnostic/scoring/figures/fresnel_2001_dielTM_dec8f_2GHz__interleaved.png) · [2005 Int 2+4](gate1_diagnostic/scoring/figures/fresnel_2005_FoamDielIntTM__joint_2_4GHz_r01.png)

[逐案例三折成绩](GATE1_CASE_TABLE_ZH.md) · [复现全部图](REPRODUCE_ZH.md)
