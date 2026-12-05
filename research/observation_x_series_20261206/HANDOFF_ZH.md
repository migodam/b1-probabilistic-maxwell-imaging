# 观测驱动 X-Series 的复现与交接

[定理、反例与结果](index.html) · [实验合同](PROTOCOL_ZH.md) · [实验手册](../experiment_handbook/)

本轮完成了 2D TE 和 3D 电介质张量 VIE 的收缩判据、观测压缩、逆级数和局部噪声界。数值见证验证了固定材料图的二、三阶相消，原始端口及留出端口均已从原方程重算。完整三材料方向在本轮已知区域内可识别。秩 2 的残差阶数仅在保留观测上成立。

## 复现

复现包保留最小项目路径。准备含 NumPy、SciPy、Matplotlib、PyTorch 的 Python 环境。PyTorch 供复用的 SRAP 模块导入，见证的线性代数用 NumPy／SciPy 双精度 CPU。工作区已有环境可以用 `Gaussian/.venv_nn/bin/python` 替代下文的 `python`。

```bash
python research/observation_x_series_20261206/witness.py --out x-series-replay
```

输出 `witness_results.json`、`witness_arrays.npz` 和 `witness_mechanism.png`。`models` 是通过所有被动性检查的主扫描，`rejected_initial_amplitude_scan` 保存首轮幅值越界。每维结果名称、支撑网格、算子、端口、三材料锚点、观测秩、噪声种子、CPU 和停机均可在 JSON 中对应。NPZ 的 `d2_` 与 `d3_` 前缀对应两个完整观测，`rejected_` 前缀对应保留失败批次。`truth_x`、`truth_y` 和候选预测用于离线核验。材料估计的输入是预定区域、锚点、训练接收增量和冻结的线性算子。

- `odx20261206_synthetic_2d_known3_samegrid` 使用 2D TE 源盘积分，4×4 胞元，32 个向量状态自由度。
- `odx20261206_synthetic_3d_known3_samegrid` 使用 3D 源球元积分，3×3×3 胞元，81 个向量状态自由度。复用了历史 SRAP 布局生成器及 Green 点核。

交付包括[代码](witness.py)、[数值与费用](witness_results.json)、[数组](witness_arrays.npz)和[机制图](witness_mechanism.png)。完整复现包附带两条旧求积模块和三维端口模块。[项目发布页](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/observation-x-series-20261206)

## 延伸验证的固定合同

后续做工程对比时，三臂分别为同锚点的 $B=0$ IBS、同锚点的复移位 IBS 和同物理模型的 DBIM。固定真实材料流形、白化、收发留出和材料初值，同时计原方程频域重解、伴随、谱设置及超过噪声门后的停止。分别记录投影残差、原端口残差和连续物理材料误差。

本轮结果限定在两个同网格玩具规模合成结构。可复用的跨网材料入口为 `base_polarization_tmte5_20261202/bp2_20261202_shell_TE_pw18x36_train12x24_noise05`，全矢量入口为 `srap_vector12/hemi_00`。这些旧观测均未纳入本轮误差阶数拟合。实测端口、不同对比张量结构、跨网格以及带噪隐式优化还需各自核验。复核先读原请求和[实验约定](PROTOCOL_ZH.md)，再定位本轮结果与数值数组。
