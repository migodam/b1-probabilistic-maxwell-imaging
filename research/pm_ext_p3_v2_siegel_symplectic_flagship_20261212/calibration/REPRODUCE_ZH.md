# 64 口复算与依赖

[校准结果](CALIBRATION_ZH.md) · [数据与算法冻结](FREEZE_ZH.md) · [观测索引](OBSERVATIONS.csv)

在项目根运行。默认工作区为 `.artifacts/pm_ext_p3_v2_siegel_symplectic_flagship_20261212/calibration`，也可以通过 `V2_RF_STORE` 指向包中的校准目录。运行环境 Python 3.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。脚本只在一个进程内执行，导入 NumPy 前固定常见 BLAS 线程数。工作站是 Apple M4 CPU，未使用 GPU 或图像盲测工作区。时间受同机其他科研任务影响，保留 CPU 和墙钟秒数。

## 从已存端点复算

只复核本轮归档需 NumPy 和 Python 标准库。在项目根运行以下命令，若已另行解压，将变量改为解压后的 `calibration` 绝对路径。

```sh
p=research/pm_ext_p3_v2_siegel_symplectic_flagship_20261212/calibration
export V2_RF_STORE="$PWD/.artifacts/pm_ext_p3_v2_siegel_symplectic_flagship_20261212/calibration"
manifest="$PWD/$p/ARCHIVE.sha256"
(cd "$V2_RF_STORE" && shasum -a 256 -c "$manifest")
python -B "$p/audit_rf.py"
```

[独立核验器](audit_rf.py) 不导入求解器、评分器或 BM 模块。它以整数递推复核离散最优，用原分母直接验证对偶余项的逐行对角占优、接地主子式、秩二曲率和原始可行差，再用正逆分式变换复核已保存的差分与两组外测。输出 [replay.csv](replay.csv)。[ARCHIVE.sha256](ARCHIVE.sha256) 中的路径均相对 `V2_RF_STORE`。

从已有数组重算表格与图，可继续执行

```sh
p=research/pm_ext_p3_v2_siegel_symplectic_flagship_20261212/calibration
python -B "$p/check_bm.py"
python -B "$p/score_rf.py"
python -B "$p/score_refine_rf.py"
python -B "$p/classify_rf.py"
python -B "$p/gap_rf.py"
python -B "$p/figures_rf.py"
```

`score_rf.py` 要求 60 对 CSV、NPZ 收齐，使用原方向权重的二进制浮点数按公共二次幂分母转成 Python 整数，复核离散目标最优性、定点对偶上界和归一方向的严格性。逐次重算辛前端的物理预测、材料方向、未见负载和跨分量见证。结果覆盖本目录的表格，另存目录时应同时复制代码。封存文件在 `predictions/`，原训练数据在 `legal/`，真值只在 `truth/`。回归参考表是首轮 P3 已有的 `sp_sdp` 128 行。

## 重新求解

建议把相同的 legal 和 truth 放入新运行目录，通过 V2_RF_STORE 指向该目录。从零重算运行

```sh
python -B "$p/solve_rf.py"
python -B "$p/refine_rf.py"
python -B "$p/score_rf.py"
python -B "$p/score_refine_rf.py"
python -B "$p/classify_rf.py"
python -B "$p/gap_rf.py"
python -B "$p/audit_rf.py"
python -B "$p/figures_rf.py"
```

中断后 `solve_rf.py --resume` 只跳过同时拥有配套预测和计时表的母观测。配套输入在发布包内，不要求安装独立 SDP 软件或读取上一轮源树。只有要从旧母数组重建新桥接压力时才额外执行 `prepare_rf.py`。原有 `P3_RF_STORE` 应指向包含首轮 `inputs/` 的校准目录，`P3_RF_CSV` 指向首轮的 `calibration/results.csv`。未设置时默认在原项目布局查找。生成阶段用旧真值重算缺失标准，按同一噪声方向配对。不可将生成器的真值字段传给估计器。

## 文件和数组

- `common_rf.py` 中的 `conditions` 是派生视图的唯一在线读出。每个母数组十行，按原环、单断、双断、双断加二邻弦、双断却沿用原标准的顺序，组内依次原噪和 20 倍。母编号 00 至 14，每件四频。
- `parent_array.py` 保留首轮 Inv_SLAM 互易多标号与环奇偶法的函数摘录。`intrinsic.py` 复用首轮右 Cayley 和解析切线，只运行 64 口固定倍率更新。`bm.py` 是可独立导入的球面和证书代码，只需 NumPy。`solve_rf.py` 同时运行旧代数、两秩球面和二邻弦动态规划。
- `predictions/<母名>.npz` 的键以行号和下划线开头。C 是实对称符号关联矩阵，L 是未定向列阵。r2、r4 保存行向量 V、符号 s、首轴 principal、轨迹 trace 及整数对偶见证。round 和 exact 保存离散候选的松弛上界。bm 和 dp 保存严格接地证书、辛图表 M、导纳 u、两种复波 h 及轨迹。shared=1 时 dp 复用 bm 的连续轨迹。raw 与 native 分别为旧法直接读出和共同的转置平均读出。
- `results.csv` 的 opt 表示精确达到离散最大值，global 表示与离线最近真列的共同方向一致，component 允许物理断开分量分别翻号。strict 表示已核验正定接地主子式。u_pct 为差分导纳相对误差，q_pct 在物理断图时允许两种等价符号，held_pct、cross_pct 对应原外载和额外跨分量外载。百分数按每个矩阵的 Frobenius 范数独立归一。sdp_lower_minus_discrete 是可行低秩目标超出整数最优的正部分，按权重绝对值之和归一，浮点末位误差不作松弛不紧证据。`summary.csv` 的每行对应 15 个配对母阵列。不同频率与噪声不能累加为独立样本。
- `refined/` 存追加诊断所用的上限 2200 步轨迹、区间翻号及发生改变的物理重放。重算时在同一环境内依次执行 solve 与 refine，两段计算对共同的前 220 步做逐位检查。不同机器求解末位及舍入并列结果允许不同。`diagnostics.csv` 的 long 为增加预算，int 为区间翻号，refined_lower 与 refined_upper 给 SDP 相对离散最优的归一差距界，未取共同方向的商。`rational_primal.csv` 用 numerator 和 denominator 保存低秩原始可行解与离散最优目标的未归一精确有理数差，strict_gap 仅看分子符号。
- `check_bm.py` 独立执行流形一、二阶导数、短图穷举与整数见证破坏测试，得到 `checks.csv` 和 `counterexamples.csv`。`figures_rf.py` 只使用结果表。PDF、SVG 可直接嵌入论文。
- `classify_rf.py` 为每个 DP 最优解重核秩一唯一性、分量多解或严格不紧。`curvature.csv` 的 z0…z63 是负曲率见证整数，energy_num、abs_num 共用 denominator，proof_lower_num/den 为严格证据的有理数下界。certified_lower、curvature_lower 使用全矩阵绝对权重总和归一，前者还取已有可行下界中的最大者。
- `gap_rf.py` 单独读取离线列方向和实际桥接标准，生成 `spectral.csv`。这里只重算理想谱隙、拉普拉斯扰动范数和正边条件，未重新选择符号。
