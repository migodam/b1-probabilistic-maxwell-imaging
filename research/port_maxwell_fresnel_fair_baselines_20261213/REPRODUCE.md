# Fresnel 3D 复现

母报告 §4.3 的 TwoCubes 与 CubeSpheres 使用已存在的 IOP 处理观测。原 [Institut Fresnel 数据采集论文](https://doi.org/10.1088/0266-5611/25/2/024001)和 [此前独立复核的数据说明](../port_maxwell_full_audit_remediation_20261211/D_FRESNEL_ZH.md)给出来源、端口及标定。这里复用归档的独立 TwoSpheres 多极标准转移。

## 运行

从 Inv_SLAM 根目录运行。CUDA 环境需要 Python、NumPy、SciPy、CuPy 和原 `refine/` 源码。传给 GPU 计算机的观测只需要 `.artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed/` 下的 `calibration.json`、`fit_observation.txt`、两件材料各自的 `*_fit.npz` 和只含键的 `*_predict_keys.npz`。

```bash
study=research/port_maxwell_fresnel_fair_baselines_20261213
bash "$study/run_t4_queue.sh"
```

队列把每种方法放在独立进程中顺序运行。各方法的 `fit.json` 列出设备、软件版本、阶段迭代、判停和原算子计数。每个预算、阶段或停机材料有 `checkpoint.json`，其中 `elapsed_s` 是主机持有该材料的时刻。`fit_wall_seconds` 是拟合结束时间。`audit.json` 记录另计的 PP 和 TP 原方程重算时间及逐频残差。已完成的拟合可保留并续跑读出。

单独重跑一条指定方法，或对已有端点再运行读出，分别使用 `run_fair.py` 和 `audit_fair.py`。两者接收同一组 `--target`、`--method`、`--refine`、`--online` 和 `--out`。合法拟合阶段不读取原始带外 TP 测量和名义几何。

## 评分及出图

评分在包含下列历史数据的工作区进行。放入母轮 `.artifacts/port_maxwell_gpu_fresnel_20261207/raw/` 的官方 `.exp` 文件、`online_verified/` 的冻结包、`colab_t4/fresnel_verified_sealed/` 的历史材料和 `colab_t4/fresnel_verified_readout/` 的 48³ 预测。评分器从实际波形键对齐每一个复数，核对 24³ 的材料和体积标尺。CPU 归档的独立 PP 重算可从上轮审计的读出目录搜索。

[复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-fresnel-fair-baselines-20261213)保留上述相对路径，包含校准、历史材料与预测，以及本轮新证据。另从 [IOP 数据页](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/data)获得四件目标的原始 PP/TP 文件。在新工作区沿用已有冻结校准，用原程序重建在线分包。

```bash
project=research/port_maxwell_gpu_fresnel_20261207
archive=.artifacts/port_maxwell_gpu_fresnel_20261207
python -B "$project/fresnel_split.py" --raw "$archive/raw" --fetch \
  --observation iop_processed --online "$archive/online_verified/iop_processed" \
  --vault "$archive/scorer_iop" --audit "$archive/file_audit_iop.json"
```

```bash
python -B "$study/score_fair.py"
python -B "$study/plot_fair.py"
python -B "$study/format_tables.py"
```

`scores.csv` 为总体端点表。各频点的逐项分数在 `wave_scores.csv`，原状态残差在 `state_audits.csv`，两阶段交接材料的独立预测在 `stage_audits.csv`。同机 DBIM 计时复查列于 `dbim_timing.csv`。旧 CIE-I 的审计计时在 `historical_cie_audit_clock.csv`。48³ 数字来自同一 24³ 材料的细分前向，三切面沿用实际反演网格。
