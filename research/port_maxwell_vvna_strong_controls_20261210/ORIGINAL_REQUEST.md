你是本项目（/Volumes/migodam's-external-brain/Research/Inv_SLAM）的实验工程师与科研审计员。请严格遵守项目根目录下 AGENTS.md 的科研约定（优先复用已冻结带噪测量与评分器、按独立目标计数、在线仅给合法输入、保留全部正例与反例，禁止篡改历史归档文件）。\
\
【物理主张与核心科研问题】\
检验在少主动通道（N_A = 4 主动 + N_B = 8 腔壁寄生，K = 20 三态码）三维定量介电成像中，一步法 Port–Maxwell 直演是否仅靠击败“无被动性约束、无协方差传递的自由 S 两阶段 Virtual VNA”才显得占优；当两阶段 Virtual VNA 升级为（a）强制无源互易约束、（b）去除不可辨识 gauge 后的精确协方差/马氏距离传递、以及（c）无源 + 协方差联合强化版后，一步法 Port–Maxwell 在 Rel-L2、IoU、未观测端口 H1、未观测频率 H2 以及总墙钟时间上是否仍然保持实质优势，还是会被追平/反超？\
\
【严格数据复用与目录隔离（禁止重造数据、禁止覆盖旧目录）】\
1\. 新建独立工作目录：\
&#x20;  \- 代码与报告：research/port_maxwell_vvna_strong_controls_20261210/\
&#x20;  \- 大文件与缓存：.artifacts/port_maxwell_vvna_strong_controls_20261210/\
2\. 必须 100% 复用已冻结的同一份带噪测量与真值评分契约：\
&#x20;  \- 主评测集：.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal/ 下的 contract.json、legal.npz、sealed.npz（含 6 个独立 3D 目标，6^3 体素，3.00 GHz 成像 + 3.36 GHz H2，覆盖 65/70/75/80/85 dB SNR 及 Ron ∈ {2.0, 3.5} Ω、one-way loss ∈ {0, 1.0, 1.5} dB 核心条件）。\
&#x20;  \- 辅对照集（检查低 Q 开腔下结论是否一致）：.artifacts/port_maxwell_highq_parasitic_20261209/near/（重点跑 70/75/80 dB，Ron=2 Ω，loss=1 dB，6 个独立目标）。\
&#x20;  \- 复用现有求解器接口与评分器：\
&#x20;    \* research/port_maxwell_parasitic_ceiling_break_20261209/inverse.py（virtual_vna, native, material_vna, \_profile, \_material_problem）\
&#x20;    \* research/port_maxwell_highq_parasitic_20261209/window\.py 与 score_window\.py\
&#x20;  \- 与已保存的普通两阶段 Virtual VNA（free-S）、一步法 Port–Maxwell（native）、固定 4 端口与理想 12 端口参考结果严格配对，不得改动任何噪声实现、正则化先验形式、初始猜测、或评价指标。\
\
【必须实现的 3 种强化两阶段 Virtual VNA 变体】\
以普通两阶段 \`vvna_free\`（已有）与一步法 \`pm_one_stage\`（已有）为基准，在完全相同的 20 码原始测量波上实现：\
\
1\. \`vvna_passive\`（无源互易约束两阶段）：\
&#x20;  \- Stage 1 强制搜索空间严格落在互易无源矩阵集合 {S = S^T, sigma_max(S) <= 1} 内。\
&#x20;  \- 推荐用光滑无约束参数化避免投影震荡：例如对称严格增生导纳 Cayley 映射 S = (I - Y)(I + Y)^{-1}，其中 Y = (L L^T + eps_p I) + i B_im（L 为下三角实矩阵、B_im 为实对称矩阵、eps_p = 1e-6），或等价的矩阵双曲正切/Cholesky Schur 收缩参数化；必须通过有限差分校验 Stage 1 精确解析 Jacobian，并确认 100% 终点的 sigma_max(S) <= 1 + 1e-12（清零此前 335 个违被动终点）。\
&#x20;  \- Stage 2 保持与原 \`virtual_vna\` 相同的最小二乘材料反演契约，便于单因素剥离“无源约束本身”的净贡献。\
\
2\. \`vvna_cov\`（Gauge 约化协方差传递两阶段）：\
&#x20;  \- Stage 1 恢复无约束或轻微正则的 \hat{S}，并构建在去除寄生端口离散符号与不可辨识 gauge 零空间后的可辨识网络参数切空间 Jacobian J_S（使用 SVD 精确剥离零空间/病态方向，明确记录截断阈值 rtol，并至少测试两组截断/阻尼策略：exact truncated pseudoinverse 与 Levenberg–Marquardt damped Fisher inverse (F_S + delta I)^{-1}，防止伪逆放大极小奇异值）。\
&#x20;  \- 计算精确费雪信息阵 F_S = J_S^T Sigma_data^{-1} J_S 及可辨识空间协方差 Sigma_S = F_S^\dagger（记录 cond(F_S) 与有效秩）。\
&#x20;  \- Stage 2 将原本普通最小二乘替换为精确马氏距离目标：\
&#x20;    min_X || vec(S(X) - \hat{S}) ||^2\_{Sigma_S^\dagger} + lambda R(X)\
&#x20;    （等价于直接用白化因子 W_S = F_S^{1/2} 作用于 vec(S(X) - \hat{S})，彻底避免显式求奇异矩阵逆的数值病态！）。必须用有限差分校验 Stage 2 目标与 Jacobian。\
\
3\. \`vvna_passive_cov\`（无源约束 + Gauge 约化协方差传递联合最强版）：\
&#x20;  \- Stage 1 在无源互易流形上求 MAP/MLE 估计 \hat{S}\_pass（确保 sigma_max(\hat{S}\_pass) <= 1），在该无源终点处计算关于互易 S 空间的观测费雪信息阵 F_S = J_S(\hat{S}\_pass)^T Sigma_data^{-1} J_S(\hat{S}\_pass)（同时检查边界贴紧 active passive constraints 的局部曲率/投影效应）。\
&#x20;  \- Stage 2 使用 F_S^{1/2} 加权马氏距离反演材料 X，同样保持相同的正则权重网格/交叉验证公平契约（注意：由于马氏白化后数据项量纲已按 sigma 标准化，必须验证与原 \`native\` 和 \`vvna_free\` 的数据项缩放完全对齐，不得因 lambda 量纲失配人为削弱两阶段！若默认 lambda 在马氏尺度下不优，必须做独立验证集/留一目标 lambda 灵敏度审计并如实报告最优 lambda 下的表现）。\
\
【必须输出的硬性审计内容】\
1\. Stage 1 诊断表：各条件下 4 种 Virtual VNA 变体的违被动率（sigma_max > 1 计数）、满 S 矩阵恢复相对误差 ||\hat{S} - S_true||\_F / ||S_true||\_F、Stage 1 有效费雪秩、以及 Stage 1→Stage 2 传递误差放大比。\
2\. 核心 70 dB 闭腔（及 65/75/80/85 dB 曲线 + 低 Q 开腔对照）的五方对比总表：\
&#x20;  \`fixed_4p\` vs \`vvna_free\` vs \`vvna_passive\` vs \`vvna_cov\` vs \`vvna_passive_cov\` vs \`pm_one_stage\` vs \`ideal_12p_ref\`，全部报告 6 个独立目标的：\
&#x20;  \- 中位值 + IQR 的 Rel-L2、IoU、H1/sigma、H2/sigma；\
&#x20;  \- 逐目标配对胜率（\`pm_one_stage\` 在 6 个目标中有几个胜过 \`vvna_passive_cov\`）；\
&#x20;  \- 同机单线程/固定预算墙钟时间与停止原因（是否撞预算上限）。\
3\. 机理诊断（必须回答“为什么”）：\
&#x20;  \- 如果 \`pm_one_stage\` 仍然显著击败 \`vvna_passive_cov\`，请定量证明原因（例如：即使加了无源性与二阶局部高斯协方差，Stage 1 在 20 码欠定/弱信号方向上的非高斯非线性误差与脱离麦克斯韦可实现流形的偏差仍会在 Stage 2 中损失信息，给出 \hat{S}\_pass 到麦克斯韦流形的投影残差与非高斯性检验）。\
&#x20;  \- 如果在某些 SNR（如 80–85 dB）或低 Q 腔下 \`vvna_passive_cov\` 追平甚至在 IoU/Rel-L2 上反超 \`pm_one_stage\`，请诚实锁定精确交叉点并作为边界结论报告。\
4\. 交付物：\
&#x20;  \- 完整可复现脚本、evidence/\*.csv、核心对比图 figures/\*.png/.pdf（含 65–85 dB 五方法曲线、70 dB 逐目标柱状图、以及关键目标的三正交 3D 切片同色标对比）；\
&#x20;  \- 中文结题报告 research/port_maxwell_vvna_strong_controls_20261210/REPORT_ZH.md 与简短 HANDOFF_ZH.md。