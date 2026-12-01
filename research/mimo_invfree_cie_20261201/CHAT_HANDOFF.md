# 无逆对角消元与欠采样 CIE 交接

本轮裁决为 **NO-GO**。单频 16／24 局域端口模拟中，无逆局部剖面改善原始波拟合。12 件 SRAP 材料的内部相对 L² 中位数在 1%、3%、5%、10% 都接近 1。1%–5% 对联合和显式逆的六个预定比较均未通过。干净独立留出波相对误差约 50%。[中文报告](REPORT_ZH.md) · [科学裁决](SCIENTIFIC_DECISION_ZH.md)

完整局域响应的外层无关非对角自能等式成立。未知对角消元后，单频互易数据的实维数上界为 240／552。用真材料和真阻抗计算的粗网响应，仍与细网的内部增量相差约 21%（中位数）。固定八个病例的独立谱分解显示，部分网格差和材料误差都进入了强可见方向。独立 Sol 将计时竞态的四个候选从原付费轨迹复算并保留原件，发现只有两种隐式方程臂的部分粗网预测存在非被动端点。[理论](THEORY_ZH.md) · [独立复核](review/REVIEW_ZH.md)

## 输入与复算位置

- 原归档在 Inv_SLAM 的 `research_inputs/mimo_inverse_locality_20261201/`。理论依据为 `MIMO_Inverse_Locality_Report_20261201.pdf` §§6、7、10、13 及 `reproducibility/MIMO_Research/`。原请求保存在本地研究目录的 `USER_REQUEST.md`。
- `data/public` 是训练读取的完整定向功率波和仪器数据，`data/oracle` 仅提供真负载。材料和留出在 `data/truth`、`data/heldout`。本轮数据已按完整观测 ID 登记。 [实验手册](../experiment_handbook/) · [冻结协议](FROZEN_PROTOCOL.md)
- `predictions_core`、`predictions_native`、`predictions_long` 保存约化全波、经典 CIE 和预定 12 秒重跑。`review/independent_metrics.csv` 保存独立重算的逐例图像、端口和成本，`review/independent_gates.json` 保存统计及裁决门。 [复现命令](REPRODUCE.md) · [证据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/mimo-invfree-cie-20261201)

Astra max 承担推导、冻结和科学裁决，Sol 分别承担细网生成、盲反演和独立评审。Neon 仅在隔离 CLI 项目中提供离线诊断意见。[Neon 复核](NEON_ADVICE_ZH.md)
