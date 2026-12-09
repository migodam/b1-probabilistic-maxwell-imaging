# 本轮交接入口

原文见 [ORIGINAL_REQUEST.md](ORIGINAL_REQUEST.md)，冻结口径见 [PROTOCOL_ZH.md](PROTOCOL_ZH.md)。主报告 [REPORT_ZH.md](REPORT_ZH.md)，复现 [HANDOFF_ZH.md](HANDOFF_ZH.md)。同一六件已曝光独立母体的全波窗口、双留出、计时、桥接和限定重放均已完成并保留原始数组。数据目录为 `.artifacts/port_maxwell_highq_parasitic_20261209`。

- `near` 与 `closed_modal` 都执行了 180 格。第一套闭腔 `closed` 的粗网匹配被细网和独立 Yee 否决，仍保留其完成前缀及原物理阵列。
- 封闭最佳合规点 `p4_k20_s70_r2_l1` 原窗 4/6 材料、3/6 联合、16.36×。`closed_budget` 是原波的九点加长，`closed_replay` 是 70 dB 的独立热噪。选点两次材料门为 5/6 和 6/6，联合门为 2/6 和 0/6。
- 全窗最佳 75–80 dB 桥接，闭腔为 `bridge_closed_modal_p4_k10_s75_r3.5_l1.5`，近场为 `bridge_near_p4_k15_s80_r2_l1.5`。两点各五臂、每臂六件。早期 20 码锚点、开放双频及弱场控制另存，具体见 [BRIDGE_ZH.md](BRIDGE_ZH.md)。
- `link` 有 1,800 个链路预算工况和 60 次独立 Maxwell 中心差。数组程序见 [link_budget.py](link_budget.py)。最终判定为 PIVOT。独立审计和数值反例见 [AUDIT_ZH.md](AUDIT_ZH.md) 与 [THEORY_ZH.md](THEORY_ZH.md)。
