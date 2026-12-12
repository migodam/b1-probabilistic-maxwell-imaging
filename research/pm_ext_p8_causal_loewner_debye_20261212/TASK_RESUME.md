# P8 研究交接底稿

2026-12-12。工作目录为 Inv_SLAM，研究目录 research/pm_ext_p8_causal_loewner_debye_20261212，运行根 .artifacts/pm_ext_p8_causal_loewner_debye_20261212。按 CLAIMS_ZH.md → FREEZE_ZH.md 进入。原输入为本轮用户委托和 research/port_maxwell_v6_blueprint_20261209/port_maxwell_report_v8.pdf（第 8、11 页）。实作以 b_regime3_run.py 与 port_maxwell_highres_3d_benchmark_20261211 的 contract.py、physics.py、score.py 为准。

委托保留 0.5–4 GHz 三臂 1× 名义六件加扩展六件，比较 band GLS、local GLS 和无源有理 Loewner / VF–GLS，检验能否通过 12/12、降噪和压制分布式竞争解。推导三场 Debye 开路复用的精确链式切线、Fisher 条件数和退化反例，并用 12³/24³、16 端口 24 码、四件组织量级三维色散体模，比较常数多频 DBIM、独立逐频、Debye–PM 的未见探头与 4.6 GHz 盲波，保留极点失败、弱色散反例、频响、切片、中文报告及复现脚本。

本轮由 A 实现者在 a/ 处理已曝光原波，B 两个实现者分别负责 b/legal、b/vault 及 b/predictions。主线程独立进行理论、物理裁决、封存后计分、复算和发布。三级冻结记录见 A_FREEZE_ZH.md、B_ACQUIRE_ZH.md、B_INVERSE_ZH.md。结果和最终作业状态从 HANDOFF_ZH.md 续读。
