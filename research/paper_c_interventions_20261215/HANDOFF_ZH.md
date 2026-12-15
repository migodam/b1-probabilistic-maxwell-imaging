# 实验交接与复算

[三页英文补充稿](paper_c_addendum.pdf) · [LaTeX 源文件](paper_c_addendum.tex)

[主文](REPORT_ZH.md) · [定理](THEORY_ZH.md) · [论文修改](PAPER_ZH.md) · [冻结合同与追加诊断](PROTOCOL_ZH.md) · [数据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper-c-interventions-20261215) · [源码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/main/research/paper_c_interventions_20261215)

## 复算入口

解压 Release 的 paper-c-20261215.zip，保留 research/ 和隐藏的 .artifacts/ 同级。已完整安装依赖的项目可直接运行下面最后一行。Python 3.13.13、Apple M4、24 GB。所用各版本见 [requirements.txt](requirements.txt)。

```bash
python3 -m pip install -r research/paper_c_interventions_20261215/requirements.txt
sh research/paper_c_interventions_20261215/reproduce.sh
```

- 默认 replay 从归档预测读回各表数字，用已知负载重新正演未见波，检查四态矩阵恒等式、离散方向、十六口雅可比和所有三维端点。它不重复整批优化。结果写入 .artifacts/paper_c_interventions_20261215_replay/。本机实际重放通过 10,404 个射频数值对照，表值最大差 0，十六口雅可比中心差分相对差 $5.22\times10^{-12}$，216 个三维估计端点重跑最大相对差 0。差分精度与机器和库有关。
- 附加参数 one 会从几何重解细网 4 GHz 开窗串联态。参数 fresh 依次从旧器件输入生成所有带噪观测、运行拟合与全部场求解，另写至工作目录的 raw/。各模块已实际运行，本轮未再串行执行整条 fresh 命令。重跑不会建立新的盲测。上游公开器件原始 Touchstone 与获取说明见[前轮归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tmtt-active-calibration-20261213)。
- 设置 PYTHON 选解释器、PAPER_C_DATA 指向解压后的 .artifacts/paper_c_interventions_20261215、PAPER_C_WORK 指向新工作区。fresh 需要同级 .artifacts/tmtt_active_calibration_flagship_20261213/kits/，已随包提供必需的十个输入与离线文件。PAPERC_JOBS 默认 3，三维批量从头求解默认串行。所有 BLAS 为单线程。
- 单独重放全波见[三维说明](em3d/REPLAY_ZH.md)。网页由 [render.py](render.py) 生成。已发表各表保留在 evidence/ 与 em3d/，复算表和图另存。直接调用单个模块会使用其默认数据目录，重算请优先用统一入口。

## 文件与样本

[474 个观测 ID](evidence/observations.csv)按研究数据族登记。频点、开关、方法和噪声从不增加独立件数。数据由本项目在已曝光条件和新冻结条件下分别生成，没有训练、交叉验证或拿测试真值调参。设计迭代见[事前及后续记录](PROTOCOL_ZH.md)。只把新增 12 套配对作为对固定 LC 决策的新样本。它们由同一团队建模，未接受外部实验室盲测。

|数据族|对象和版本|采集或求解|关键证据|
|---|---|---|---|
|paper_c_rf_20261215|255 个观测。5 份已曝光器件记录，原 ID 为 tmtt13_kit_器件名_reciprocal|[四态](minimum.py)、[固定 LC](fixed_lc.py)、[排支](certificate.py)、[时序](scan.py)、[漂移估计](velocity.py)|[频率证书](evidence/cert_frequency.csv)、[每次扫描](evidence/drift.csv)|
|paper_c_loss_20261215|36 个观测。12 个前端与 DUT 的独立配对|[电路、选择和离线核对](prospective.py)|[全结果](evidence/new.csv)与[分支](evidence/new_audit.csv)|
|paper_c_switch_20261215|75 个观测。15 个已曝光 DUT，沿用 tma_n16_dXX_f4_l04_k1__base 的原始种子，新端口访问|[采集及原始对照](access.py)、[共享原点](pooled.py)、[更强监测](dense_monitor.py)|[未约束](evidence/access.csv)、[迭代内无源](evidence/projected.csv)、[稠密对照](evidence/dense_monitor.csv)|
|paper_c_em3d_20261215|72 个观测。独立 Yee 双微带装置 1 件|[场模型](em3d/EM_ZH.md)|[归档文件明细](em3d/PACK_FILES.csv)|
|paper_c_hybrid_20261215|36 个观测。与上一行同一件，已看过前两网格|[混合标准补测](lc_field.py)|[完整端点](evidence/hybrid_field.csv)|

射频目录下 legal/ 为各观测容器。不同方法只能按代码中的状态切片访问，不能把容器中其他标准当作可用观测。pred/ 为封存的估计，truth/ 和 seeds/ 含离线参考及合成用无噪波，禁止传给估计器。各阶段 *_locked*.json 在离线评分前记录预测。三维观测的相对路径以 em3d/ 为根，legal/ 里的 clean 与 noisy 分开调用，fields/ 仅在离线复查。原对话、未公开稿件和用户本机路径不放入证据包。

原始实测件由 [LibreVNA](https://github.com/jankae/LibreVNA/blob/e21e2fe218b7cc61dca85f3897a945711118389d/Documentation/Measurements/Measurements.md)、[Gregory 的 NPL MAT 58 数据](https://eprintspublications.npl.co.uk/9304/)及 [NIST 混响室数据](https://doi.org/10.18434/mds2-4091)提供。NPL 只实测一口，另一口匹配。Murata 互易代理有 10 个原生选择频点最大奇异值超过一，对应的严格耗散定理不能直接调用。原始记录及互易代理的区别见[前一轮报告](../tmtt_active_calibration_flagship_20261213/index.html)。X3 和新串联留出均为数值级联。

## 时间边界与风险

[各表时间](evidence/times.csv)记录单机 CPU 总和、各任务历时之和及中位数。表内 2,244 条为不同估计或条件记录，部分共享同一采集及计算前缀。数字不能直接相加为整段运行时间。

|阶段|实测成本|计费范围|
|---|---|---|
|四态与频带实验|55 个端点 CPU 0.80 秒，另 20 个固定 LC 端点 0.37 秒|含图表与波预测，不含数据拷贝。新 12 件决策与对照按共享前缀分别列出|
|六种时序及追加估速|1,080 次 CPU 20.98 秒，另 180 次 3.87 秒|每次包含一件全部 101 或 141 频点。时长换算独立于求解耗时|
|十六口三批估计|命令实历分别为 102.13、169.02、136.58 秒|三进程，含七初值、验证、权重及评分。另有一次名义布线设计约 0.25 秒。无约束基准出现病态警告，保留失效输出|
|三维常规和附加|常规场首尾约 848 秒，CPU 合计 956.4 秒。27 个附加求解各自历时求和 175.6 秒|批次部分重合，见[时长表](em3d/cost.csv)。18 次混合标准场累计历时 43.0 秒，CPU 21.15 秒，两个噪声视图共享|
|计算与装置的区别|三维 G3 六态场求解中位数 77.32 秒|这是模拟计算时间。没有测量 VNA 实物扫描时间|

所有代码和原始读数供复算与质疑。分支误差下界的全块版本在逐式复查中补入了零态的误差项，已重跑受影响的表。主要覆盖数未改变。未检验商用连接器、焊盘加工公差共变、开关过渡波形或实板重复性。四态证书只约束已知标准的特定无源模型。
