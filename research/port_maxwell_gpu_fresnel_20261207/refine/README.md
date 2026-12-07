# Port–Maxwell 三维 T4 实验与 Fresnel 实测盲测

2026-12-08 · 81 源真机比较与完整双球定标

**三维全波求解已在 Google Colab 的 Tesla T4 上运行。** 对峰值介电常数 8 的 $32^3$ 偏心核壳，在 240 个 Arnoldi 方向/源的预算下，带被动性校正的 Fourier–Local 加回收让 16 个源全部通过原方程 $10^{-5}$ 的验收。试验中的 Jacobi–GMRES、Jacobi–BiCGSTAB 和 Jacobi 加回收均为 0/16。较轻的 $24^3$ 双体上，Jacobi–GMRES 已足够快。这个对照检验的是固定材料的场求解。 [T4 原始账本](evidence/operator_pilot_t4.json)

把同一核壳扩到 81 源，校正的 Fourier–Local 加回收在 49.50 s 完成 81/81，最坏原残差 $4.03\times10^{-6}$。未修复的 Fourier–Local 在 55.02 s 内为 0/81，Jacobi–GMRES 在 38.60 s 内为 0/81。轻一些的 $24^3$ 双体上，最快合格的是 Jacobi–BiCGSTAB 4.95 s，被动代理加回收为 5.55 s。更大预算的同精度比较、频率间临界条件和原谱 Vector CBS 各有独立作业。 [81 源逐列账本](evidence/operator_core_t4.json)

| 实例 | 方法 | T4 墙钟 | 合格源 | 最大原残差 |
|---|---|---:|---:|---:|
| $24^3$ 双体，$\varepsilon_{\max}=5$ | Jacobi–GMRES | 1.185 s | 16/16 | $2.97\times10^{-6}$ |
| 同上 | Fourier–Local 被动代理和回收 | 1.420 s | 16/16 | $3.63\times10^{-6}$ |
| $32^3$ 核壳，$\varepsilon_{\max}=8$ | Jacobi–GMRES | 4.730 s | 0/16 | $1.77\times10^{-3}$ |
| 同上 | Fourier–Local 被动代理和回收 | 8.149 s | 16/16 | $3.76\times10^{-6}$ |

原方程复核从 CPU 移到 T4。$32^3$ 的 8 列双精度场从 0.790 s 降到 0.0163 s，独立 CPU 实现的场相对差 $3.53\times10^{-16}$。这是物理残差核的时间。跨材料回收可直接用已保存的 $GU$ 刷新 $M_X U$。在实际的 12 源材料步上，这个过程少做 6 次回收卷积，两臂均通过残差，但加入缓存的一臂总体用了 1.447 s，重新计算的一臂用 1.385 s。 [推导与适用条件](THEORY_ZH.md) · [实测逐列结果](evidence/operator_pilot_t4.json)

**Fresnel 使用重新核对后的双球定标。** 发射和接收用数据文件角度，电磁场以 $e^{-i\omega t}$ 求解后取共轭再映到测量。完整双球多极参考在 21 个频点的留出角上，PP 平均约 23.1%，TP 约 30.7%。8 GHz 两个观测版本的 TP 为 40.6% 和 41.1%。先导版遗漏了螺旋度基的极化耦合项，相关预测已退出正式评分，三个测试目标的留出答案尚未读取。 [坐标、相位和 TwoSpheres 标尺](TWOSPHERES_ZH.md)

给定 TwoSpheres 的名义材料，$24^3$、$32^3$、$48^3$ 三个网格的 8 GHz 全角 TP 相对多极误差分别为 66.76%、43.10%、21.74%，三个网格的原方程残差均低于 $4.1\times10^{-6}$。细网格正演耗时 17.11 秒。该组对照量出离散化对高频跨极化复波的影响。 [正演网格数据](evidence/twospheres_grid_t4.json) · [T4 计费、求解残差与缺陷见证](T4_GPU_ZH.md)

三组方法用完整双球版本重跑三个实物和两个观测版本。采用同机 FP64 复核和 210 秒共同拟合预算，三件实物的预测先落盘，五组留出答案留在离线评分端。 [盲测冻结合同](FREEZE_ZH.md) · [三维 CIE-I 算法对照](CIE3D_CONTRACT.md) · [Chaumet–Belkebir 算法对照](CHAUMET_CG_CONTRACT.md)

## 复现入口

- [T4 状态比较](operator_t4_study.py) · [同一个物理后端](gpu_backend.py) · [Fourier–Local](fourier_local.py) · [跨源回收](block_recycle.py)
- [实测反演](run_fresnel_t4.py) · [同卡顺序运行和恢复](fresnel_t4_campaign.py) · [离线封存评分](score_t4_release.py)
- [前一轮局部负虚移位](../README.md) · [现有 Port–Maxwell 论文比较](../../port_maxwell_revision/comparison.html)
