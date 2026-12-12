# 高 Q 闭腔复算

[报告](REPORT_ZH.md) · [事前合同与时钟修订](FREEZE_ZH.md) · [主实验](../REPORT_ZH.md)

## 同一工作树或复现包

运行环境为 Mac mini M4、Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1、threadpoolctl 3.7.0，单进程，BLAS 限一线程。复算入口内部设线程变量。代码以 `research/` 和 `.artifacts/` 所在目录为项目根，按相同相对路径恢复。以下命令从根目录运行。

```sh
Q=research/pm_ext_p7_adaptive_codebook_20261212/cavity
export PYTHON=python3
sh "$Q/reproduce.sh" score
```

`score` 从封存的三百份预测复算表格、逐次重放控制器、独立复验材料与双留出，再画图。默认写到 `.artifacts/pm_ext_p7_adaptive_codebook_20261212/cavity_replay/evidence/`。原预测目录不改动。速度只描述当时机器与负载，重放的费时会不同。

```sh
export WORK="$PWD/.artifacts/pm_ext_p7_adaptive_codebook_20261212/cavity_run2"
sh "$Q/reproduce.sh" dev
sh "$Q/reproduce.sh" run
```

`dev` 仅用独立开发件，复算决策耗时、切线与差分、全维与 20 维边际 logdet。 `run` 复制已分离的输入，执行全部采集、反演、预测、封存、评分及独立核验。用新目录重跑，原目录中断可用 `resume`，其检查点粒度为完成一条臂。离线装配与尚未写出的分项耗时无法从意外中断恢复。`prepare` 可代替 `run` 从父轮完整数据重新拆分，下面列出两项额外输入及共享的父算子。

- [高 Q 原始数据](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209) 的 `.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal/` 下 `contract.json`、`legal.npz` 和 `sealed.npz`。
- [60 码热噪方向](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_parasitic_ceiling_break_20261209/handoff.html) 在 `research/port_maxwell_parasitic_ceiling_break_20261209/evidence/` 的 `legal_3d.npz` 和 `sealed_3d.npz`。原闭腔扫描只到 20 码，这份档案提供同一组 60 码热噪的后续方向。
- `research/port_maxwell_highq_parasitic_20261209/` 的 `window.py`、`geometry.py`、`score_window.py`、`config_closed_modal_dual.json`。
- `research/port_maxwell_parasitic_ceiling_break_20261209/` 的 `acquire.py`、`design.py`、`evaluate.py`、`fit.py`、`forward.py`、`inverse.py`、`network.py`。

最后两项是所有模式共享的父算子。输入完整 ID 为 `pmpc09_3d_01` 至 `pmpc09_3d_06` 后接 `/closed_modal/p4_k20_s70_r2_l1` 或 `/closed_modal/p4_k20_s80_r2_l1`。所有独立物体均在上轮曝光。P7 没有新增真值或调整材料生成器。

## 数据分工

|文件|访问范围|
|---|---|
|`config.json`、`public.npz`|原空场、配置、名义端接、544 码、开发件模型地板与顺序。控制器不接收标本 ID|
|`instrument.npz`|采集模拟器的 12³ 目标 S、原会话元件偏差和原噪声方向。逐次请求只返回此次已付读数|
|`oracle_only.npz`|主三臂及等驻留诊断全部完成后才生成先知码，仅读取 6³ 材料|
|`prediction_geometry.npz`|独立新站、3.36 GHz 八个保留码、空场阻抗，不含目标波|
|`scoring.npz`|真材料和 H1/H2 清洁、带噪、空场复波，离线生成时原样拆分。在线拟合和选码不读|
|`predictions/*.npz`|每件、每 SNR、每时限和臂一份。实对比度 `x`、无负载 S、码编号与向量、训练复波与预测、双留出预测、四次或更少的逐轮状态与计时和 TRF 轨迹|
|`empty_cost.json`、`oracle_cost.json`|一次设计、切线、装配和全量运行费用。空腔表中同一已知 SNR、K、时限可跨目标复用。先知含离线真值费用|
|`pilot.log`、`timeout_030/`|独立开发件测速与 300 ms 首次失败的五个完整端点、旧时钟源文件和中断说明 interruption.json|
|`seal.json`、`replay_check.json`|完整预测与结构清单、原 20 码重放偏差|

`prepare.py` 仅在生成阶段接触原归档并拆分公开、仪器与评分数据，`capture.py` 模拟加载。反馈函数 `core.step` 的输入限于已采码及复波、当前估计、名义模型、先验、噪声和公共候选。各臂终局不继承中间估计。 `experiment.py` 对全部文件做有限值、形状、顺序与物理残差检查后写清单。 `score.py` 再打开评分包。 `audit.py` 用清单内每一条前缀复演决策，直接解包含零材料格的完整 648 维场方程，交叉检查三维场、互易切线和双留出。

[四臂 240 行](objects.csv) · [同驻留空等 60 行](empty_pad.csv) · [逐轮决策](rounds.csv) · [中位数](summary.csv) · [场和局部方差](field_metrics.csv) · [评分检查](score_checks.json) · [重放检查](audit.json)

单轴噪声字段为 `thermal_sigma` 和 `model_sigma`，拟合使用两方差之和。 `*_noisy_contrast_relative` 的分母为带噪减空场，`*_clean_contrast_relative` 的分母为清洁减空场。旧评分器的 `*_noisy_norm` 使用清洁分母，保留用于历史比较。 `over_sigma` 使用复 RMS 热噪声。 `iou`、`inside_rel_l2` 与 `volume_ratio` 为原 0.35 阈值，后缀 `_30` 为本轮阈值 0.30。`fine_` 前缀把 6³ 估计按体素细分后与 12³ 独立采样材料比较。

`rounds.csv` 中 `fixed_next_gain_given_cl_past` 直接使用等驻留静态码本的同位置四个码，`fixed_next_overlaps_past` 标识是否与闭环历史重叠。图和 `field_metrics.csv` 改用空腔贪心顺序中尚未被闭环使用的前四个码，避免重复下发。两者只用于已封存轨迹的机制诊断。场图数组包含在复现包的 `field_maps.npz`。

## 解封后计算预算诊断

[`EXTENSION_ZH.md`](EXTENSION_ZH.md) 在主评分后固定延长规则。 `reproduce.sh score` 读取独立的 `extended/extended_seal.json` 与 60 个预测文件，运行 `score_extended.py`。 `run` 和 `prepare` 在主结果生成后额外调用 `extended.py`，默认两个进程并行，每进程 BLAS 单线程，环境变量 `EXT_WORKERS` 控制进程数。此项完全重启反演，复算原 45 步轨迹并付全部费用，不修改原 300 份端点。原采集只付一次。主、补充合同分列。

[主配对表](cavity_contrasts.csv) · [逐对](cavity_pairs.csv) · [90 步逐例](extended.csv) · [45 与 90 步排名](extended_contrasts.csv) · [费用与前缀复验](extended_audit.json)
