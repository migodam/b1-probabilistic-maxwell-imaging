# 复现 D2 Fresnel 双留出实证

需要已有 B1 项目依赖目录 `research/srap_cie_array_study_20261121` 和其原生 R8/R2/R6/R10 求解模块。项目完整版根目录可自动发现，也可用 `FRESNEL_WORKSPACE` 指定。逐源掩码 Soft-Visible CIE 源文件直接来自 Track 4，随本目录保存。运行需要 Python、NumPy、SciPy、threadpoolctl 和 Matplotlib。

从 [Fresnel 数据站](https://www.fresnel.fr/3Ddatabase/) 进入原始附件，将 2001 的 8 个 .exp 文件放入 `2001_iop_17_6_301/`，将 2005 附件解压并把 8 个 .exp 文件放入 `2005_iop_21_6_S09/`。原始测量全数由暗室作者公开。项目内对应档案目录为 `research/delegated/a2_literature/data/`。其他位置可用环境变量指向包含这两个子目录的父目录。 [2001 IOP 原始附件](https://iopscience.iop.org/article/10.1088/0266-5611/17/6/301/data) · [2005 IOP 原始附件](https://beta.iopscience.iop.org/article/10.1088/0266-5611/21/6/S09/data)

在本实验目录运行以下命令。机器需为 NumPy/SciPy 提供单线程 BLAS。测试所用 Mac arm64 的实际数值库见运行清单。所有付费候选轨迹严格记录时间检查点。不同机器在同 CPU 预算内会到达不同迭代数，精确重评分从随报告封存的端点材料和复场开始。

```bash
python3 prepare_d2.py
python3 geometry.py
python3 invert.py --workers 3
python3 predict.py --workers 3
python3 score.py
python3 report.py
```

若在 Git 工作树之外保存较大数据，可对各命令传相同的 `--out /absolute/destination`。已有同名完成的运行端点可恢复复用，改合同后请选择新输出文件夹。预测完成后再评分。公开的预测包含由反演材料前向计算的复场，评分脚本重建原始目标数据。在线训练/留出测量临时包不随派生结果分发。

- `CENSUS.csv` 为 140 个“档案文件＋频率”记录，含每个剔除原因。
- `CASES_AND_MASKS.json` 记录实际训练源、接收点、逐源掩码规模、空场标定和留出计数。重新生成的数据包保存确切 Tx–Rx 行映射。
- `GEOMETRY.csv`记录等边数 Ewald 单元覆盖、有限距离近场 Born 的 DCT(5×5) σmin 代理和入射能量代理。
- `runs/`含两种端点材料、训练复场和时间账。 `predictions/`含两种空场标定下的双留出、源留出和接收留出全波预测。两个封存清单绑定规模、文件和失败状态。
- `PAIRED_SWEEP_SCORES.csv`、`PAIRED_FREQUENCY_SCORES.csv`、`PAIRED_PHYSICAL_CONFIGURATIONS.csv`逐级按记录、同物体同频重测和独立物理配置归并。 `PORT_SCORES.csv`保留每臂每指标及离线模型诊断。

预算敏感性直接复用主暗室回放的八个历史频次。示例为同一目标机器的本地依次运行。若在同一 CPU 亲和区域统一跑 30 秒，输出同时保留其本机 10 秒前缀。

```bash
python3 long30/prepare_subset.py
python3 invert.py --out long30 --workers 8 --raw-cap 30 --raw-only
python3 predict.py --out long30 --workers 3
python3 score.py --out long30
python3 long30/report_budget.py
```
