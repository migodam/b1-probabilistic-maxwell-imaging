# 谱半径与不动点，本轮研究问题（2026-12-12）

检验端口低秩加载对可见模阻尼、传播范数和前向谱半径的影响，区分暗模不变性、固定材料迭代及非线性反演。检验参考变换再还原的精确性，并比较相同预算下的原频反演与盲预测。否证目标包括任意被动加载都能收缩、暗空间中任意向量都能保护谱值、前向收缩必然让反演更快、实测第一阶段停滞一定源于谱半径。
原输入为 research/port_maxwell_v6_blueprint_20261209/port_maxwell_report_v8.pdf、experiment_handbook、operator_fixedpoint_isp_20261202、port_maxwell_highres_3d_benchmark_20261211 和 port_maxwell_full_audit_remediation_20261211。请求保留六体模，增加 εr 6–9 偏心核壳和空心立方体，24³/32³ 独立细网，DBIM-LM、FFT-CIE-I、Cayley、PS-CIE 与 Port-Cayley 比较。TwoCubes 与 CubeSpheres 210 s。结果需有定理、反例、谱、曲线、连续误差、IoU 和未见数据。
