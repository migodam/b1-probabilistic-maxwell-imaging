# Port–Maxwell 三维 T4 实验与 Fresnel 实测盲测

2026-12-08 · T4 真机比较、双球定标与三件实物的冻结盲测

**Fresnel 的 22 份反演预测和 12 份细网格预测已封存并评分。** 反演只看 4.00–7.25 GHz 同极化的 13 个频点，其中 5.25 GHz 留出。表中是用重建的材料直接预测 7.50、7.75、8.00 GHz 的跨极化复波，相对误差为 100% 等价于该组全预测为零的误差。 [五组留出分数、三切面、体积与完整计费](results/README.md)

| 实物 | DBIM–LM 互易回收 | 3D FFT-CIE-I | Chaumet–Belkebir CG | 低频粗网起步 + 短重启 DBIM–LM |
|---|---:|---:|---:|---:|
| TwoCubes | 79.6% | 99.8% | 90.7% | **54.6%** |
| Cylinder | 102.9% | 100.2% | 102.1% | 104.1% |
| CubeSpheres | 81.6% | 100.1% | 84.7% | **54.2%** |

最后一列同时改变了初值和内解策略。它先在 $12^3$ 上用合法的低频数据估计材料，再在 $24^3$ 上拟合同一批 13 个频点，内解使用较短的 GMRES 首次重启。总拟合预算仍为 210 秒。两个改善对象的名义体积 IoU 分别从 0.592 到 0.715、从 0.243 到 0.413。Cylinder 的这一列 IoU 只有 0.080，连训练同极化误差也有 89.8%。三件实物各计一次，两个观测版本以及各频点是配对读数。

保持每个重建材料的空间分布，改用 $48^3$ 场求解，12 个官方漂移校正对照的三频跨极化误差最多移动 1.19 个百分点。两个改善对象的短重启结果变为 55.7% 和 53.0%，Cylinder 仍为 104.3%。当前 Cylinder 失败已经出现在所拟合的复波和材料上。这个对照检验固定材料的场读出，细网格上的材料重新拟合是另一项实验。 [三频复波逐频与复验费用](results/README.md)

**圆柱的开封后诊断找到高度失配。** 上下照射的同极化相位在两种观测下都给出约 +36.75 mm 的有效中心高度。用这个高度重算名义圆柱，$48^3$ 等效格距的 4 GHz 同极化误差由 133.3% 降到 20.0%。原评分表的名义 Cylinder IoU 以 $z=0$ 为约定，体积比较需结合此项位置证据阅读。 [严格对称下界和已知物体正演对照](CYLINDER_ZH.md)

原始总场减空场与官方漂移校正均做了同条件对照。以 CubeSpheres 的 DBIM–LM 互易回收为例，原始差波得 59.4%，官方版本 81.6%。Cylinder 的直接端口与互易端口在相同拟合预算下分别消耗 473,076 和 237,326 次 MVP，总墙钟分别为 267.4 和 241.1 秒，带外跨极化误差分别为 104.2% 和 102.9%。这个结果给出了端口互易在该预算下的计算量减少及其预测结果。 [两套观测与相同预算对照](results/README.md)

## 三维原方程 T4 实测

**三维全波求解已在 Google Colab 的 Tesla T4 上运行。** 对峰值介电常数 8 的 $32^3$ 偏心核壳，在 240 个 Arnoldi 方向/源的预算下，带被动性校正的 Fourier–Local 加回收让 16 个源全部通过原方程 $10^{-5}$ 的验收。试验中的 Jacobi–GMRES、Jacobi–BiCGSTAB 和 Jacobi 加回收均为 0/16。较轻的 $24^3$ 双体上，Jacobi–GMRES 已足够快。这个对照检验的是固定材料的场求解。 [T4 原始账本](evidence/operator_pilot_t4.json)

把同一核壳扩到 81 源，校正的 Fourier–Local 加回收在 49.50 s 完成 81/81，最坏原残差 $4.03\times10^{-6}$。未修复的 Fourier–Local 在 55.02 s 内为 0/81，Jacobi–GMRES 在 38.60 s 内为 0/81。轻一些的 $24^3$ 双体上，最快合格的是 Jacobi–BiCGSTAB 4.95 s，被动代理加回收为 5.55 s。更大预算的同精度比较、频率间临界条件和原谱 Vector CBS 各有独立作业。 [81 源逐列账本](evidence/operator_core_t4.json)

| 实例 | 方法 | T4 墙钟 | 合格源 | 最大原残差 |
|---|---|---:|---:|---:|
| $24^3$ 双体，$\varepsilon_{\max}=5$ | Jacobi–GMRES | 1.185 s | 16/16 | $2.97\times10^{-6}$ |
| 同上 | Fourier–Local 被动代理和回收 | 1.420 s | 16/16 | $3.63\times10^{-6}$ |
| $32^3$ 核壳，$\varepsilon_{\max}=8$ | Jacobi–GMRES | 4.730 s | 0/16 | $1.77\times10^{-3}$ |
| 同上 | Fourier–Local 被动代理和回收 | 8.149 s | 16/16 | $3.76\times10^{-6}$ |

原方程复核从 CPU 移到 T4。$32^3$ 的 8 列双精度场从 0.790 s 降到 0.0163 s，独立 CPU 实现的场相对差 $3.53\times10^{-16}$。这是物理残差核的时间。跨材料回收可直接用已保存的 $GU$ 刷新 $M_X U$。在实际的 12 源材料步上，这个过程少做 6 次回收卷积，两臂均通过残差，但加入缓存的一臂总体用了 1.447 s，重新计算的一臂用 1.385 s。 [推导与适用条件](THEORY_ZH.md) · [实测逐列结果](evidence/operator_pilot_t4.json)

## 双球校准与评分顺序

发射和接收用数据文件角度，电磁场以 $e^{-i\omega t}$ 求解后取共轭再映到测量。完整双球多极参考在 21 个频点的留出角上，PP 平均约 23.1%，TP 约 30.7%。8 GHz 两个观测版本的 TP 为 40.6% 和 41.1%。先导版遗漏了螺旋度基的极化耦合项，正式评分统一使用修正后的双球版本。 [坐标、相位和 TwoSpheres 标尺](TWOSPHERES_ZH.md)

给定 TwoSpheres 的名义材料，$24^3$、$32^3$、$48^3$ 三个网格的 8 GHz 全角 TP 相对多极误差分别为 66.76%、43.10%、21.74%，三个网格的原方程残差均低于 $4.1\times10^{-6}$。细网格正演耗时 17.11 秒。该组对照量出离散化对高频跨极化复波的影响。 [正演网格数据](evidence/twospheres_grid_t4.json) · [T4 计费、求解残差与缺陷见证](T4_GPU_ZH.md)

两套观测的定标参数版本是 `TwoSpheres-treams-full-helicity-L10-iop_processed` 和 `TwoSpheres-treams-full-helicity-L10-raw_difference`。材料和复波预测先落盘封存，随后由本机打开五组留出复波。粗网格预测的最大 FP64 原方程相对残差为 $8.51\times10^{-6}$，细网格读出为 $4.00\times10^{-6}$。Colab 回收了第一台 T4 后，保留了该卡上已封存的官方 TwoCubes DBIM 和 CIE-I 结果，其余使用第二台同型号 T4 串行完成。总墙钟包括拟合前后的实际工作。 [盲测冻结合同](FREEZE_ZH.md) · [三维 CIE-I 算法对照](CIE3D_CONTRACT.md) · [Chaumet–Belkebir 算法对照](CHAUMET_CG_CONTRACT.md)

## 复现入口

- [T4 状态比较](operator_t4_study.py) · [同一个物理后端](gpu_backend.py) · [Fourier–Local](fourier_local.py) · [跨源回收](block_recycle.py)
- [实测反演](run_fresnel_t4.py) · [同卡顺序运行和恢复](fresnel_t4_campaign.py) · [$48^3$ 细网格读出](fresnel_fine_readout.py) · [离线封存评分](score_t4_release.py) · [评分表和图](results/README.md)
- [前一轮局部负虚移位](../README.md) · [现有 Port–Maxwell 论文比较](../../port_maxwell_revision/comparison.html)
