# 本轮原请求与执行边界

用户要求以实测散射矩阵线性重组的 VE-Host-Nulling 做 Gate-0/Gate-1 闪电检验。Astra Max 负责广义 Rayleigh、衍射自由度、噪声、假阳性、DIVE 与非均匀背景 SOM 以及独立裁决。Sol 及实现子代理负责物理体检、分阶段盲解、等墙钟基线和真阴性。只用 Mac CPU，输出根为 .artifacts/isp_xudong_20261203/dir2_virtual_exp_nulling/。遵循 Inv_SLAM 根 AGENTS.md 和实验手册。

- 线性叠加指固定介质内对发射幅相线性。在线只允许以已测训练矩阵后验右乘形成 KA，禁止真宿主掩码进入波束选择。先以标准基线估计宿主，再以宿主内总场加岭为分母、候选区总场为分子求广义特征波束，最终材料通过原完整训练端口全波审计、源和接收双留出以及纯宿主阴性。
- Gate-0 约十分钟。复用上一轮的全环/半环分离强弱柱和删柱阴性、单频强闭壳加弱核和删核阴性、原多频有损/无损闭壳加弱核及纯壳，补一个独立围柱族。各列理想和盲宿主场谱、真实弱/强域焦比、15%–30% 宿主误差结合 10% 观测噪声的功率 SINR、阳阴差统计。理想增益 <1.5× 或绝对 SINR <1 时及时停止该场景。相关分离强弱或多频/薄壳出现盲稳健增益 ≥2× 且 15% 宿主误差下仍成立时立即进入 Gate-1。
- Gate-1 至少两独立合成几何及对应匹配阴性，附 Fresnel 2005 FoamDielIntTM 与 FoamTwinDielTM 的低对比泡沫/高对比塑料同色标图及三折双留出。四臂 DBIM+TV、Soft-Visible CIE、常规 Two-Stage Inhomogeneous-BG DBIM、Blind VE-Host-Nulling 加原物理审计。墙钟费用一致，报告弱幅真值比、弱区 IoU/定位、纯宿主同位置假阳幅度严格 <25%、强宿主和原双留出非退化。相对两个 DBIM 对照同时提高弱恢复，并通过真阴性、强宿主、双留出和 Fresnel 时才晋级，否则出 NO-GO。
- 交付 THEORY_VE_NULLING_ZH.md、GATE0_GATE1_REPORT_ZH.md、ASTRA_VERDICT_ZH.md、COST_LEDGER.json、REPRODUCE_ZH.md、聚焦场图、阳阴同色标重建，以及可引用网页和交接。
