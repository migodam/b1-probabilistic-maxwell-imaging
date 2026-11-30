# R13/R14 配对反演网格复核

冻结的公开输入覆盖 **R13 12 件和 R14 4 件**。都是原先在 \(36^2\) 生成观测、在 \(24^2\) 反演的独立材料。每件增设同一次带噪采集上的 \(36^2\) 反演。\(36^2\) 不在本轮训练反演网格 \(24^2,32^2,40^2\) 中。两张图按同一材料配对，计数仍是 16 件。端口分布是 9 件 12 发 × 48 收、6 件 6 发 × 48 收和 1 件 12 发 × 24 收。[冻结的 16 对公开输入](grid_transfer_public/MANIFEST.json)

## 同一观测，两种反演网格

\(Y\) 的全部复数值、源和接收编号、收发端位置、掩码、噪声球半径、\(k_0\)、物理域和材料盒 \([0.02,20]\) 都沿用历史公开包。公开初始反差为常值 0.1。保持各方法自身已冻结的初值策略和先验。先验的原离散实现按边取均值，因此两张网格上的边惩罚均值来自同一公式，对应的连续平滑尺度可能不同。两侧评测均用同一批封存权重和同一评估入口。

反演盒宽 \(0.96\lambda\)。每格中心按 \(x_i=(i+1/2)h-0.48\)、\(h=0.96/n\) 计算。仍用历史 R13/R14 圆盘半径 \(a=0.45h\) 和原点源幅相。每源入射在相应格点直接求值

\[
B_{it}=\frac{i}{4}H_0^{(1)}(k_0|x_i-x_t|),\qquad
S_{ri}=\frac{i\pi k_0a}{2}J_1(k_0 a)H_0^{(1)}(k_0|x_r-x_i|).
\]

观测和 Green 函数使用历史复数相位约定。Green 圆盘远场系数与 \(S\) 一致，格内自项为 \(i\pi k_0aH_1^{(1)}(k_0a)/2-1\)。空间展开仍按 \((y,x)\) 行优先。卷积用 TAP 原有的零延拓 Toeplitz FFT 嵌入，大小由 `next_fast_len(2*n-1)` 决定。两张网格的 \(E_0\) 采用同一物理采样公式和源号顺序。

这套公式已在全 16 件 \(24^2\) 原公开行上复放。入射和接收算子逐元素相等。稠密 Green 最大绝对差 \(1.83\times10^{-17}\)、最大相对 L2 差 \(1.55\times10^{-15}\)，其 FFT 核的最大相对差 \(2.08\times10^{-15}\)。新增的 \(36^2\) 文件仅含公开观测和反演所需的算子。准备程序先核对登记中跨网格名单恰为这 16 件，再按字段白名单读取 `data_public`，并保存逐案原算子误差和不变项。[复现入口](grid_transfer.py) · [逐案核验](grid_transfer_public/MANIFEST.json)

## 封存与评分

这 16 件及其历史结果已有项目曝光。当前扩网格是对已登记测量的配对迁移复核。正式训练未读取这些材料、观测或几何。两侧所有方法的合资格预测在同一个封存记录中核验后，独立离线程序才读取原始 `sealed_truth` 的 `material_coarse` 和 `material_forward`，分别在 \(24^2\) 和 \(36^2\) 原网格评分。前者沿用 R13/R14 主表，后者直接用当时生成测量的材料场。合资格壁钟和复场物理残差沿用对应预测的原回执。

另将两种预测按完全重合的物理块保守平均到共同 \(12^2\) 网格，块大小分别为 \(2\times2\) 和 \(3\times3\)。两者都按 \(36^2\) 真材料的 \(3\times3\) 块平均作为参考。这个比较给出同一分辨率的判读，与各自原生网格的全图 L2、内部 L2、背景 L2 和 IoU 并列。细网格消除了原采样中的一部分离散模型差，因此跨网格能力首先看每张网格上学习方法和长物理的配对差，再看两者随网格改变的差。历史 HQ 计数用全图 L2≤0.5 且 IoU≥0.7，失控用全图 L2>1.5。

## 调用

在本目录下用相同 Python 环境运行。已冻结的输入可直接复用。新目录可用 `prepare --directory` 单独重放。

```sh
python -B grid_transfer.py prepare --directory /path/to/new/grid_public
```

正演和推理用 `load_grid_public(obs_key, directory)` 读取边长 36 的 `Case`。从冻结清单读 16 个键，键后缀为 `__paired_inverse36`。标准 `eval_inputs.describe_public` 与 `baseline_eval.save_prediction` 可直接记录预测。保留两张网格中的同一组运行后执行封存，以下用 CUDA 一例。

```sh
python -B grid_transfer.py seal --predictions24 results/primary_online \
  --predictions36 results/grid_online --seal results/GRID_PREDICTIONS_SEALED.json \
  --arms soft_cie,avl_repaired,avl_cie_net,iclm_vl,vl_som_net --backend cuda_graph
python -B grid_transfer.py score --predictions24 results/primary_online \
  --predictions36 results/grid_online --seal results/GRID_PREDICTIONS_SEALED.json \
  --arms soft_cie,avl_repaired,avl_cie_net,iclm_vl,vl_som_net --backend cuda_graph \
  --scores results/grid_transfer_scores.csv
```

当前已完成公开输入冻结和 16 个包的重新加载核验。实际恢复、资格回执、两网格联合封存与评分由共同评测运行写出。
