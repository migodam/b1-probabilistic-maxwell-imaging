# 在线反演与原频候选审计

将每格点的实介电对比度记为 $\chi=\varepsilon_r-1$，极化电流记为 $P$，原始电场为 $E_P=B+GP$。`G` 是 `te_operator.py` 的开放域矢量 TE Green 算子，`R` 在拟合端口预测散射电场。在线入口逐个读拟合 NPZ，输入只包括带噪复场、拟合源/接收坐标与极化、频率、网格、噪声级及材料盒。所有比较臂都使用同一原频 `G` 和 `R`。留出源、留出接收和材料区域的评估独立运行。

## 比较臂

| 输出名 | 辅助状态残差与积分方程 | 当前电流空间 |
|---|---|---|
| `e_nie_soft` | $\beta(P-\chi E_P)/(1+\beta\chi)$，按阶段用 `8, 2, 0.5`，沿用 NIE 2016 图 7 高对比 Austria 的三个 β 值。采用本轮的 TE 算子、软空间和统一步数。 | 共同软 FFT-TSOM |
| `e_cie1_soft` | $(P-\chi E_P)/(1+\chi)$，E-CIE-I 的 `β=1`。 | 共同软 FFT-TSOM |
| `e_cie1_staged_soft` | 同一 E-CIE-I 方程，按阶段用 `6, 1, 0.5`，沿用 CIE-I 2019 图 15 闭壳例的三个 β 值。 | 共同软 FFT-TSOM |
| `d_pullback_soft` | $P-\chi(E_P+P)/(1+\chi)$，分别执行 D 代数与导数，记录与 E 表达的数值差。 | 共同软 FFT-TSOM |
| `d_flux_soft` | D 拉回残差，同场残差乘迹归一的 $W=(I+L_h)/(1+\operatorname{tr}(L_h)/\dim)$。 | 共同软 FFT-TSOM |
| `som` | $P-\chi E_P$，冻结数据确定性分量，优化完整接收谱补空间。 | 全补空间 |
| `csi` | $P-\chi E_P$，直接交替更新全空间电流和材料。 | 全空间 |
| `dbim` | 每步精确求原模型畸变背景，用 $R(I-\chi G)^{-1}\operatorname{diag}(E_P)\,\delta\chi$ 的局部线性预测进行有界更新。 | 实材料空间 |

D 拉回与 E-CIE-I 的逐步校验按共同 `β=1` 计算。D 加权的 $L_h$ 是 $24\times24$ 原生网格上周期前向差分梯度的正交投影，零频置零，梯度符号为 $e^{i k_j h}-1$。其二次型增加归一化残差的纵向相对权重，迹归一让整个分量空间的平均权重维持一。格点 Hodge 权重是辅助求解器的度量。物理开放域 Green 与材料盒均保持原样。界面严格面通量守恒由另一个离散检验处理。

五个软 FFT-TSOM 臂逐拟合观测取同一接收矩阵 SVD。保留奇异值至少为 `0.5 × 噪声级 × 最大奇异值` 的方向，至少一维。记可见右奇异向量为 $V$，保留谱最小范数电流为 $J_d$。参数为 $P=J_d+(I-VV^*)F a+Vb$。每个极化用相同二维正交 FFT，保留方形截断的最高频格 `3, 5, 8`，每档 30 次更新。软可见位移 $b$ 的二次罚系数为 `0.05`，按同一个入射场能量权重归一。初始系数 $a,b$ 皆零。普通 SOM 也取 $J_d$ 为中心。CSI 从同一个 $J_d$ 启动，首步以后允许完整电流变化。

## 初始化、更新和审计

主实验将合法实材料置为共同常数 `χ=0.35`。第二初始化从相同的拟合端口数据解正则化的一次 Born 线性问题，固定 12 次 L-BFGS-B 上限，使用同一材料盒。每族用对象 ID 最小者（`001、005、009、013`），跑双孔径、10% 噪声以及三个配对因果臂 `e_cie1_soft、d_pullback_soft、d_flux_soft`。DBIM 使用相同初始材料，每轮求原模型状态并生成畸变接收矩阵。原始数据项为每源复场残差平方除以其测量能量，状态项为每源状态残差平方除以入射场能量，两项均对源取平均并乘 $1/2$。所有方法共用 `1e-4` 平方差分与 `1e-4` 平滑 TV，二者分别按每个差分方向的边数取均值，TV 平滑值 `0.01`。

联合臂每轮先执行一次逐源 Polak–Ribière+ 与精确二次线步长，再用完全一致的界盒 L-BFGS-B 接口做至多四个材料步。DBIM 使用同样的材料内迭代上限，并对畸变材料增量施加 `1e-3 × 平均雅可比列平方范数` 的局部阻尼。按公共实验预算固定阶段，不调用 NIE 或 CIE 原论文的阶段停止门。

每条轨迹最多 90 个外步，墙钟上限 18 秒。步 `0、6、12、18、24、30、42、54、60、72、84、90` 触发原物理审计。用原 FFT 算子作用到单位基，组装离散 `G` 后直接分解 $I-\operatorname{diag}(\chi)G$，重新得到物理电流和拟合端口预测，并用独立 FFT 检查物理方程相对残差阈值 `1e-8`。DBIM 的精确解可在其原频候选审计和紧接的畸变更新之间复用，计数保留缓存命中。任何候选只在审计已完成、位于实际墙钟前缀内时可换入。选择规则最小化原频拟合数据项和共同材料先验之和，严格同分保留较早者。最终外步的原样材料另存。墙钟从拟合文件读取开始，含算子设置、SVD、各步和审计，排除结果序列化。越界完成的审计和外步实际结束时刻保留在轨迹中。

`receipt.json` 含拟合 NPZ 的 SHA-256、选中步、每次审计的实际结束墙钟、CPU 时间和算子计数。`snapshots.npz` 依审计顺序存 `step`、`chi` 和 `pred_fit`，另有 `raw_chi` 与 `selected_chi`。`iterations.jsonl` 记录所有完成的外步。等外步分析按各臂共同完成的审计步截断。等墙钟分析按同一真实预算截断。两种分析再独立运行离线材料与真正留出场评分。


## 论文和可重复入口

NIE 阶段系数取自 Zhong 等人 2016 年论文的高对比 Austria 算例图 7。 [NIE 原文 DOI](https://doi.org/10.1109/TAP.2016.2535492)

CIE-I 阶段系数取自 Zhong 与 Xu 2019 年闭壳算例图 15，`β=1` 固定臂用于等价代换和纵向加权的机制对照。 [CIE-I 原文 DOI](https://doi.org/10.3390/jimaging5020027)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python research/d_cie_flux_inversion_20261201/invert_online.py --jobs 1
python research/d_cie_flux_inversion_20261201/invert_online.py --jobs 1 --init born --methods e_cie1_soft d_pullback_soft d_flux_soft
python research/d_cie_flux_inversion_20261201/verify_online.py
```

两条命令读取生成完毕的 `data/train`。用 `--fit` 可显式指定个别拟合输入。不同墙钟协议应使用独立 `--output` 目录。

## 36×36 网格敏感性

每族高对比对象 `004、008、012、016` 的双孔径、10% 噪声使用与 24×24 主实验完全相同的复场输入。仅修改反演网格为 36×36。两个固定 β 因果比较臂共用 90 外步、原审计节奏、物理视野、FFT 格频率、材料盒及先验。两臂的时间上限均为 75 秒。一次仅基于拟合观测的计时试跑在系统并发状态下以 33.45 秒完成 90 步，CPU 计 13.69 秒。

```bash
python research/d_cie_flux_inversion_20261201/invert_online.py \
  --methods e_cie1_soft d_flux_soft --jobs 1 --wall 75 \
  --output research/d_cie_flux_inversion_20261201/results/grid36 \
  --fit research/d_cie_flux_inversion_20261201/diagnostics/grid36/train/*.npz
```

## 等价代换的浮点复算

沿每个软空间轨迹逐步用共同状态代入两种 `β=1` 残差，最大相对差为 `2.46e-15`。104 个 A/B 配对保留各自的浮点计算顺序。复杂体 `016` 全孔径 10% 与 20% 的显式 D 拉回出现可重复的后段微扰放大，后者第 90 步最大逐像素差为 `0.02116`，相对材料 L2 为 `0.00408`。在这两个反例上，仅将等价残差改为同一运算顺序，12 个审计材料及拟合场数组均逐位相同。 [复算回执](results/pullback_replay.json)

```bash
python research/d_cie_flux_inversion_20261201/replay_pullback.py
```
