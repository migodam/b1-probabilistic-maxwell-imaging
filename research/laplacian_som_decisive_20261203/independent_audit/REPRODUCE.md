# 复现 96² 独立细网重解

先完成主实验 Phase 1B 在线四臂，让 `../results/online/` 中包含冻结的 16 份 NPZ。作为同一研究目录从本目录调用。

```sh
env VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  /tmp/inv-slam-laplacian-som-20261203/bin/python -u run.py \
  --wait-seconds 600 --workers 2 > RUN.log 2>&1
```

若不使用本轮本地环境，按 [Phase 0](../phase0/REPRODUCE.md) 建装 Python 3.12 环境。留出真复场和端口布局来自父研究的 `../../tm_scattering_pathology_20261202/data/private/`，有噪拟合复场来自其 `data/public/`。脚本记录所用源代码、在线 NPZ 和父档 NPZ 的 SHA-256。按孔径复用同一离线求解器。完全相同的 32² 栅格在同视图中复用一次已算预测，表中注明复用来源和零新增费用。指定 `--output` 可将结果另写入一处。

`RESULTS.csv` 与 `RESULTS.json` 保留所有入选记录、预算、实际测量分母定义和异常，每件视图的 `--predictions.npz` 保存 32² 材料及细网复预测。独立求解的费用与选解使用的 32² 已付时钟分别记录，前者未加进在线预算。前向输入固定为候选材料，方程求解残差用于验证计算收敛。边界材料的差分机器舍入原值保留。
