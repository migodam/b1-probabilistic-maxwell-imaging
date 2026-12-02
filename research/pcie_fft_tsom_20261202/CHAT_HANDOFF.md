# P-CIE 交接

九点物理逆可以压低全空间 Hessian 的谱。夹进原 FFT-TSOM 非等距坐标后出现可复核的反例。直接以原合成列构建受限 Gram，四份固定材料测试的极值谱比在 1.5 到 2.7。固定材料八项 Hard/Soft 配对中，精确 FFT Gram 的实付时间均低于九点受限 Gram。 [理论](THEORY_PCIE_ZH.md) · [结果与边界](REPORT_PCIE_ZH.md) · [数值表](TABLES_PCIE_ZH.md)

单频原始预测先封存，独立采用原无损圆盘核重算状态与真值或留出。多频采用已付 RTX 1λ 前缀，并按原时间窗逐频移交。当前可运行入口、资产父档和任务限制见复现。 [复现](REPRODUCE_ZH.md) · [观测来源](DATA_SOURCES_ZH.md) · [GPU 冻结计划](GPU_PLAN.json)

Mac 单频 208 条观测均完成。R13/R14 的同实盒修正和 Fresnel 的粗方向对照已复算。RTX 仍在礼让 Carve 确认训练。RTX 正式表保持等待返回状态。 [交付状态](DELIVERY_STATUS.json) · [算子费用](COST_LEDGER.csv)

[归档发布](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pcie-fft-tsom-20261202)
