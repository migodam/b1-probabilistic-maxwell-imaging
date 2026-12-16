# 三篇论文的补实验　哪些结论经得起配对检验

**A 的分离已经出现在第一次求解更新方向时。B 在预定的八个阈值上都保住了计数优势。C 的四态准用不能担保差分精度，器件侧开窗检测也明显依赖频率。** 这四项是原始数据曝光后的机制检验。三份 LaTeX 原稿均保留。下面的英文句供作者选用，列为应删的句子概括越界推断，不代表原稿逐字引文。

[冻结与更正](FREEZE_ZH.md) · [数据和复算](HANDOFF_ZH.md) · [逐阶段计时](data/timing.csv) · [复算记录](logs/verify.log) · [完整归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/abc-mechanism-audit-20261216)

|检验|独立单位|原档锚点|本轮新增证据|
|---|---|---|---|
|[A1 更新方向](A_ZH.md)|6 件介质|Band II 两臂负梯度余弦均为正|重建 2,316 行，36 个同点检查，6 件配对重冻续程|
|[B1 全码秩](B_ZH.md)|1 颗参考球|原 RWG 消元 63，S1 已知上界 52|四频全码复扫，8 个阈值，双向材料子空间迁移|
|[C1 标准公差](C1_ZH.md)|12 对合成前端和器件|三档准用 835、271、0，各 972 点|21 种元件条件，5 条测量策略，逐点与整段成本|
|[C2 双面留出](C2_ZH.md)|1 个三维微带设计|G3 开窗 4 GHz 无噪残差 0.579960%|9,000 次独立封墙定阈，27,000 次条件评估|

频率、网格、算法、几何扰动、同物噪声和时序在单位内配对。所有结果均沿用 Inv_SLAM 项目已生成的输入。算法选择阶段没有读取本轮用于评价的真值或独立验证波。C1 在需要第五次标准测量时才向按需路线提供相应标签读数。C1 的已表征对照另外获得实际标准矩阵。

## A1　固定权重也转正后，方向和返回点各起什么作用

**原主张。** 虚拟端口阻尼能改变高 Q 反演的初始方向。历史单频示例给出异号结果。独立 Yee 六频数据允许检验同号时会发生什么。

**旧档重建。** 两带共 12 组同物训练观测，8³ 反演对 16³ 真值。按原调用顺序拆开试探、接受、物理返回。Band II 的材料相对 L² 中位数为 Fixed 1.151、VPD 0.522，留出波通过 0/6 与 5/6，联合通过 0/6 与 2/6。Band III 的 VPD 与 Rev-Hop 都联合通过 4/6。旧文件的返回行、材料和分数已核对。

**新增检查。** 在 Band II，负梯度、未加盒约束的 LM 步、实际接受步三种余弦中位数，Fixed 依次为 +0.246、−0.365、+0.073，VPD 为 +0.478、+0.803、+0.809。同点重算时，两臂向量残差相对差小于 $10^{-12}$。共用绝对加载及等长截断后，首步 VPD 在六件上仍都更接近真值。等长和交换曲率属于事后诊断。

![Step directions from the same starting point](figures/A_decomposition.svg)

**后续路径与反例。** 满足条件后执行 A1c，仅在 Band II 改用每步重冻导数并以相同动态目标验收。两臂均走完各自的 45 秒内共 66 次前向，均无拒步。逐步重冻的返回中位 L² 为 0.559，VPD 的 0.522 在六件上均更低。但 H1 有四件更差，在 VPD 首段末再做同点试探，六件上反而是重冻一步的材料误差略低。VPD 首段末可合法返回的联合通过数为 4/6，最终降至 2/6。不能根据离线评分回改停止时刻。

**最强可写英文句**

> On six previously evaluated Band II materials, both initial negative gradients aligned with the truth direction, yet the median cosine of the first accepted update was 0.073 with fixed weights and 0.809 with VPD. With the same dynamic acceptance objective and forward budget, VPD returned a lower material error than per-step refreezing on all six materials.

**应删或收窄**

> A positive initial gradient alignment explains recovery, and the dynamic tangent improves every subsequent step.

**限制和未决。** Band III 四个试探的重建位移绝对差超过 0.01。活动集对舍入敏感，旧设备未记录自由步掩码。直接采用存档位移与返回点，未把近似重建充作原始值。未运行单频复刻、320 格、额外 Q 或天线、首段交换和新材料盲测。

[完整 A1](A_ZH.md) · [轨迹 PDF](figures/A_trajectory.pdf) · [逐件图](figures/A_objects.pdf) · [逐步表](data/A_steps.csv) · [同点表](data/A_same_point.csv) · [配对续程](data/A_refresh.csv) · [位移精度](data/A_precision.csv)。复算包中的 `a/run/trace_*.npz` 保存回放量，`a/same/*.npz` 保存同点导数所需的场、差分和步向量，`a/run/fit_*.npz`、`pred_*.npz` 为新拟合与封存预测。各数组目录相对于 `.artifacts/abc_mechanism_audit_20261216/`。

## B1　改变检测阈值后，秩突破和方向迁移是否同时成立

**原主张和原档定位。** 对一颗标定球，四频每频总驻留 20、两回波分别配平，S2 消去共用的 120 列装配扰动后仍能超过 S1 的全码上界。表 I 的球已知装配 77 属于早期时序，图 1 与表 IV 的 76 属于候选池重选表。表 III 的同码分配平为 RWG 62、P7 61，驻留上限 4 为 63、61。两模型共用切换码时仍须分别求驻留。

**新增阈值证据。** 对四频整体投影一次，沿用冻结场、噪声及 S2 时序。每频检查 6,561 个码，只把证书尾项除以 $\tau^2$。校回 16 份最终证书和 828 行历史截断值，逐阈值取可用的最小上界。下表差距为实得减向下取整后的上界。

|时序|1σ 的 S2 消元|S1 已知 / 消元上界|八个扫点最小差距，已知 / 消元|
|---|---:|---:|---:|
|原 RWG|63|52 / 48|+7 / +10|
|共用码、独立配平 P7|61|54 / 51|+5 / +7|

![Threshold dependence of achieved ranks and upper bounds](figures/B_gap.svg)

**反例。** 若只保留 1σ 优胜投影，128 项比较中有 11 项未分离。恢复已存在的其他合法截断维数后，128 项差距全部为正。只在 $\tau=0.5,0.75,0.9,1,1.1,1.25,1.5,2$ 上作此判断。相同候选池旧码与旧驻留的前 61 维最大主角 25.28°，双向均有 61 维达标。这个旧驻留在 P7 端不满足原双回波等式。另用限 4 且分别配平的方案，最大主角 46.96°，双向均仅保住 60 维。原 2.90% 是固定旧表已知装配的全谱差，消元后同表为 5.28%。

**最强可写英文句**

> On the calibration sphere, after joint removal of assembly sensitivities, S2 exceeded the known-assembly all-code bound for S1 by at least seven directions in the original RWG model and five in the separately balanced P7 model at each of eight tested thresholds from 0.5 to 2 noise units.

**应删或收窄**

> The 2.90% spectral discrepancy proves that both field models detect the same material directions under any switching schedule.

**限制和未决。** 结论限于球附近的离散材料切线。双精度残差和双侧 $10^{-6}$ 复核没有给出区间算术意义的舍入证明。未运行连续阈值证明、增密有限元、重新搜索布局、盲测重放。0.9、1、1.1 均分离，未触发新证书搜索。

[完整 B1](B_ZH.md) · [逐行时序](data/B_plan_map.csv) · [阈值表](data/B_threshold.csv) · [子空间](data/B_subspace.csv) · [分离图](figures/B_gap.pdf) · [主角图](figures/B_subspace.pdf)。数组 `b/s1_costs.npz`、`b/s1_cuts.npz`、`b/*_S2.npz`、`b/cross.npz` 给出逐码代价、原截断维数、谱、右基和迁移结果。

## C1　四态名义放行能否控制差分导纳误差

**原主张和原档复核。** 精确 LC 标准与有界读数误差下能用无源性排除另一支。按件配对复用原噪声，12 对器件 × 81 频点在 0、6、15 dB 的原准用各为 835、271、0。合计 1,106 个准用点的明确错支为 0，全部 2,916 点的接收扰动超过 $6\times10^{-4}$ 的计数为 0。15 dB 强制四态出现 5 个错支，原规则均拒绝。

**新增容差与成本。** 仅改第四态的 C 或 L，偏差为 ±0.1%、±0.5%、±1%、±2%、±5%，同件跨频一致。包含零偏共 61,236 个配对位置。0 dB、C +1% 时，在前后均名义放行的 830 个频点上，差分误差超过 1% 的计数由 27 变到 188，其中新增 163、消退 2。新增点遍及 11/12 对器件。放行变化很小，尾部恶化显著。失配时离线方向对应有不可判项，不能按零错支处理。

![Component offset and accepted error tails](figures/C_tradeoff.svg)

**反例和对照。** 6 dB 的一对器件在 1.375 GHz，C +0.5% 时仍被放行，误差由 4.785% 升至 5.197%。0 dB、C +5% 时，放行中 98/774 超过 5%，补读标签后仍有 110/198 超过 5%。已知实际标准的混合五态将该条件的逐件中位数再取中位从名义混合五态 2.283% 降至 0.262%。这个对照假设获得额外表征信息。1% 和 5% 仅用来展示尾部。

精确标准下，0 dB 逐频补测节省 14.32%，按整段扫频补测仅节省 5.56%。6 dB 对应 4.65% 和 0%。历史 0.265240% 和 0.258500% 来自同五套实测代理上不同的目标函数与实现，两版均保留，未用二者相减解释单一算法收益。

**最强可写英文句**

> Across twelve paired simulated fixtures at zero added loss, a +1% capacitance offset increased the number of differential-admittance errors above 1% from 27 to 188 among the same 830 nominally accepted frequency bins.

**应删或收窄**

> Four-state branch exclusion guarantees differential accuracy with uncharacterized LC standards, and a fifth reading always repairs any remaining error.

**限制和未决。** 保留精确标准下的代数结论。未运行联合元件漂移、实体开关板、独立标准计量或裸 DUT 台架参考。五套历史代理仅器件数据源自 LibreVNA、NPL 和 NIST 实测，开关与前端为数值级联。读数节省不能当作仪器时间节省。

[完整 C1](C1_ZH.md) · [放行](data/C_acceptance.csv) · [共同比较](data/C_common.csv) · [条件尾部](data/C_tail.csv) · [整段费用](data/C_sweep_cost.csv) · [图 PDF](figures/C_tradeoff.pdf)。`c/fits.lock.json` 指向各偏差下的 `c/legal/`、`c/pred/` 和 `c/scores/` 配对数组。

## C2　0.580% 的开窗异常能否从重复读数中分辨

**触发原因与旧档核对。** 为判断能否保留双参考面检测建议而执行。G3 是 `vertical`，4 GHz 开窗的 q 侧无噪残差 0.579960%。`fine` 是 G2，对应 0.609315%。在重放前追加锁定 G3，两个网格的无噪与旧噪声均保留。

**新增检验。** 复用一套屏蔽双微带几何的三种构型。每频每档先用独立的 1,000 次封墙读数确定两平面各自的第 99 百分位，锁定后另测封墙、开窗、移位各 1,000 次。三频三档共 36,000 次均为唯一可行根。训练、p 和 q 验证噪声独立。下表为原噪声档，分母每格 1,000。

|GHz|p 封墙误报|p 开窗检出|q 封墙误报|q 开窗检出|q 移位检出|
|---:|---:|---:|---:|---:|---:|
|1|5|6|7|56|1,000|
|2.5|7|8|5|1,000|1,000|
|4|14|9|8|1,000|1,000|

![Hold-out residuals and detection rates](figures/C2_detection.svg)

**反例。** 4 GHz 的 q 侧开窗检出率条件区间为 99.62% 至 100%，封墙误报率区间为 0.41% 至 1.57%。1 GHz 的 q 侧开窗仅 56/1,000，若留出波保持无噪则为 181/1,000。移位也会触发报警。4 GHz 开窗的裸导纳误差中位数仍约 2.18%。

**最强可写英文句**

> For the simulated G3 aperture at 4 GHz and nominal receiver noise, an independently calibrated q-side threshold flagged 1,000 of 1,000 aperture trials and 8 of 1,000 closed-wall trials. At 1 GHz it flagged only 56 of 1,000 aperture trials.

**应删或收窄**

> Dual-plane validation reliably identifies bypass leakage across the band at a guaranteed 1% instrument false-alarm rate.

**限制和未决。** 频率依赖和移位混淆均保留。区间仅描述固定几何、条件阈值下的 Monte Carlo 波动。未运行多几何、装配、共同温漂和真实仪器重复性实验。

[完整 C2](C2_ZH.md) · [原始网格](data/C2_reference.csv) · [封墙阈值](data/C2_null.csv) · [误报和检出](data/C2_rates.csv) · [图 PDF](figures/C2_detection.pdf)。`c2/p_*.npz` 保存带噪训练波和预测，`c2/metrics_*.npz` 保存两种留出噪声口径与裸导纳误差。
