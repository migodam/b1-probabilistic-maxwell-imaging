# 主报告续接

这一轮的物理结论是：已知端口加载可以分开一部分射频误差和材料效应。可用范围由实际工作点的测量、差分波的信噪比、以及对未见复波的预测共同决定。旧报告的核算数据见 [严重度审计](AUDIT_FINDINGS_ZH.md)，建议正文先交代问题、再用下列结果解释边界。

## 正文和图表落点

| 现位置 | 建议替换与实验依据 |
|---|---|
| 概要、§2.5 | 分三次说 C2 的 1.18% 绝对散射、19.34% 差分、0.16% 加载波。改名「六态代数初始化与原波精修」。将 425 MHz 64 口结果写成同宽阻值的配对对照，明示分布桥的高频退化。 [C2 历史统计](evidence/c_c2_archived_stats.csv) · [配对阵列](figures/c_array_scaling.pdf) |
| §3.2、表 4、图 2c–4 | 保留 1× 的 0.932%/1.471%、等时收益和两端口/四端口原样计算。把器件灵敏度、候选根、跨频偏差分行写。四个尖锐共振算例中，0.5 pF 的候选根选择正确仍存在宽带误差。 4.57–5.62 倍限于 1×，原 48 格中的比值范围为 4.286–5.917。 [表 4 复算](evidence/f_table4_replay.csv) · [B 主图](figures/b_regime3_audit.pdf) |
| §5.1、图 5–6 | 区分「已知材料、额外加载波」与「反演材料、未见收发/频率」。图 6 典型双体完整模型 Rel-L2 0.603、H2 1.74σ，删反馈为 1.193、11.75σ。六件完整模型中仍 0/6 同时达两个噪声门。计算步加速另放计时段。 [图 5 复核](evidence/f_figure5_vector_rf.csv) · [图 6 复核](evidence/f_figure6_vector_material.csv) |
| §5.2、图 7–8 | 将 4 口、10³/20³、带噪工作点及机械应力作为主体，原两口图留为低噪机制见证。冻结同一物理场景和独立接收/频率，明列工作点需要的额外观测。 [PCB 图和切片入口](A_PCB_ZH.md) |
| §5 末段，实测对照 | 从公开 Fresnel 仪器观测写清共同 VIE、位姿和分组。24³/48³ 分别为反演和固定材料的带外正演。Cylinder 摆位解释只用拟合频率用于估位，移位拟合已曝光。 [英文表](d_fresnel_tables_en.md) · [观测合同与引用](D_FRESNEL_ZH.md) |
| §6.2、图 9 | 将闭腔 0.11944 与全格 0.03889 分开。将 3.00 GHz 对比增益和单列 3.36 GHz 回波分开。遮蔽、高反射等条件保留实际区间。 [图 9 替换图](figures/f_rank_and_echo_corrected.pdf) |
| §6.3、表 6、图 10–11 | 45 步指标保留为有预算的结果，补同波 200 步及两阶段均加长的端点。较空闲时段复跑，70 dB 直接法 0.319、两阶段约 0.399，75 dB 三法在 6³ 标签上均约 0.309。H1/H2 旁注明是否对带噪观测和实/复误差尺度。未知相位的 75 dB 再级联用另一观测组。 [表 6 复算](evidence/f_table6_replay.csv) · [停机复跑](evidence/e_vvna_both_stages_repeat.csv) · [预算](evidence/f_observation_budgets.csv) |
| §6.4–6.5、表 7、图 12–15 | 216 体素的结构上界、实际数值秩、热噪有效秩、材料分量能量分别写。计时注明按逐码额外常驻操作数，报告两种共享-LU。背景 1×/4×/16× 和端接失配量级用独立段落。 [表 7 复算](evidence/f_table7_replay.csv) · [统一相位五锚图](figures/e_closed75_phasor_anchor_averaging.pdf) |
| §7 | 写清台架需记录空腔空载重复性、板面开关幅相、上游温漂以及目标平台的位置可靠性。20 fF 和相位试扫阈值均来自模型，实体板验收阈值要以实测误差预算定。 |

## 正文术语与公式

- 把裸空腔导纳记为 \(U_{\mathrm{bg},p}\) 或 \(U_{\mathrm{bg},q}\)。把负载反馈因子记为 \(H_L=(I+Y_LZ_{\rm oc})^{-1}Y_L\)，保留 \(U_{\mathrm{oc}}=Z_{\rm oc}^{-1}\) 表示理想电压驱动。标定方程的运算顺序、Maxwell 正演、仪器波读出分别明确参考面。端口数 \(N\) 与复合 LFT 矩阵可分别用 \(N\) 和 \(\mathcal N\)。
- 从两分支 Schur 补得到 \(P_s(U_t)-P_s(U_b)=Y_{pq,s}R_s(U_t)(U_t-U_b)R_s(U_b)Y_{qp,s}\)，其中 \(R_s(U)=(Y_{qq,s}+U)^{-1}\)。对 s 与 OFF 分开应用，逆块在两终端上都须存在。界控制的是**标准迁移**，馈路相位与空腔工作点的变化另外传播。
- 复数网络常见时谐约定为两种。实参考阻抗下，整条响应由一种约定转入另一种时应共轭，保持级联的每个块和端接口径一致。这个转换在 A 的 q 面接口已经存在，E 的归档桥接另行做了同约定重跑。
- 链路预算代码用的白化矩阵为 \(C=(\sigma_{\rm th,axis}^2+\sigma_{\rm model,axis}^2)I + J_\gamma\Sigma_\gamma J_\gamma^T\)。\(\sigma_{\rm model,axis}\) 来自开发件网格差的一种各向同性代用值。只热噪的切片须明确把该项和开关容差设零。解析区间对固定导数及固定协方差成立，实际计算用保存的载荷转移余项上界。
- 原文把间接隐藏口三态示例的全网络误差写成了 \(2.90\times10^{-19}\)，更正为 \(2.90\times10^{-13}\)。离网独立波误差是 \(4.34\times10^{-18}\)。环形谱间隙是 \(4\sin^2(\pi/N)\)，尺度估计方差还依赖观测噪声和求解器。5 个同面并联态证明的是该加载族内的规范限制，其他物理干预也可能消除该规范。

## 可并入的英文图注

路径以审计目录为根。IEEE 双栏可直接使用 `\includegraphics[width=\textwidth]{...}`。附件名同时有 PDF 与 600 dpi PNG。

| 图文件 | 推荐 caption |
|---|---|
| `b_regime3_audit.pdf` | *Dispersive three-arm calibration under component mismatch and across six previously unused passive loads. Local and full-band estimates use the same recorded arm waves. Errors are normalized by the bare target–background admittance difference. Independent load prediction and the scan-wise branch consistency test provide different checks.* |
| `c_array_scaling.pdf` | *Differential-admittance recovery with identical label-resistor ranges, matched state noise, and six units of total dwell. Markers show medians over 15 paired circuits. Thin whiskers reach the 95th percentile for the finite-switch model.* |
| `d_fresnel_heldout_comparison.pdf` | *Measured cross-polarized scattered fields at 7.50–8.00 GHz for three Fresnel objects. The inverse solves use a 24³ material grid. The 48³ calculation re-evaluates the same material. The dashed line gives the norm of the zero-scattered-field prediction error.* |
| `e_closed75_phasor_anchor_averaging.pdf` | *Five-anchor averaging in a 75 dB closed-cavity circuit model with a consistent phasor convention. Curves and bands give the median and interquartile range across six targets. Recovered 6³ materials are also scored against the 12³ generating labels. The 0.42 line marks the threshold originally defined on 6³ labels. Background and target dwell budgets are shown in the accompanying table.* |
| `f_rank_and_echo_corrected.pdf` | *Detectable material rank for four geometries on the single-frequency, 15-code development slice with 1 dB one-way feed loss. White markers give the 64-term approximation. At 80 dB, the dual-band closed cavity exhibits a stronger first return and fewer detectable material directions than the open near-field geometry.* |

## 数据、脚本和实际运行入口

从项目根执行。`audit=research/port_maxwell_full_audit_remediation_20261211`。计算全程保持父实验目录只读。A、B、D 的解释器、父归档和实际复现命令随各章交付。

原波、中间数组与源码分为 RF 和成像两包。解压保留相对目录，Fresnel 官方原始观测按 D 节来源另取。 [复现数据](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-full-audit-20261211)

| 入口 | 依据或命令 |
|---|---|
| PCB 重放与重测 | [A 工作点](A_PCB_ZH.md) |
| Regime III 噪声与新负载 | [B 复现与告警](B_REGIME3_ZH.md) |
| C2 与 64 口模型 | `python -B "$audit/c_broadband_rf.py" all`。需要父 `active_calibration_phase2_20261203`、`active_calibration_v3_20261203` 及 `report_v3` 中的 RF 代码。 |
| Fresnel 封存波与物理前向复算 | [D 来源、掩码与命令](D_FRESNEL_ZH.md) |
| 闭腔背景平均与强基线 | `python -B "$audit/e_closed75_average.py" all`，`python -B "$audit/e_closed75_average.py" all --phasor-consistent`，`python -B "$audit/e_vvna_stopping.py" all`。较空闲时段重放用 `python -B "$audit/e_vvna_stopping.py" all --later-host-replay`。再运行 `python -B "$audit/e_score_fine_material.py"` 复算 12³ 生成标签上的材料分数。父归档保留强基线、闭腔真值及对应 q 面读出。 |
| 图表及公式复算 | `python -B "$audit/f_report_replay.py"`，`python -B "$audit/render_audit_figures.py"`。 [逐图来源](evidence/f_v6_figure_sources.csv) |

台架验证的优先次序由这些结果给出。先测空腔工作点及静态夹装重复性，再测第三臂和多状态开关触点。到材料成像时，每个设置都需保留未参与反演的新接收和原波。合成电路、实物 Fresnel 和未来的原位 PCB 台架各有独立证据链。

查验从封存数组独立得出的数字以及正文应保留的限制。 [独立审读](REVIEW_ZH.md)
