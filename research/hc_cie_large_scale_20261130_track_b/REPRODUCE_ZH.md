# 复现单频大电尺寸试验

主运行只需要 NumPy、SciPy 和 threadpoolctl。绘图另需 Matplotlib，网页另需 Python-Markdown。代码在 Python 3.13 的 Apple M4 与已有的 XINAN Windows 研究主机上运行。源文件按本目录结构放齐，新运行的候选写入 `results/replay`。

```bash
python3 -m pip install -r requirements.txt
./reproduce.sh replay
```

可用 `TRACK_B_PYTHON` 指定现有 Python 环境，`TRACK_B_WORKERS` 指定并发。每条反演进程单线程。墙钟方案写在 [冻结参数](FROZEN.json)，不同机器的完成步数和截止时刻会自然变化。要逐元素重放生成器，参照 [生成器便携核查](GENERATION_PORTABILITY.json)。正式反演所用设备、顺序和 CPU 掩码见已封存的 `results/confirmation/RUN_SCHEDULE.json`。

已有生成数据与候选后，`./reproduce.sh score` 重算原频可用候选的归档选择、盲评材料和留出端口。已有评分后，`./reproduce.sh figures` 仅根据封存材料重做图与按对象的统计。单次公开反演入口接一个观测文件。`batch.py` 运行某物体的五臂时轮转方法顺序。

发布附件 `synthetic_online.zip` 含本轮实际训练端口，`evidence.zip` 含封存选点、逐源资格和离线材料及留出场。解压到源码目录后可从 `score` 或 `figures` 开始。 [同项目发布附件](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/track-b-single-frequency-20261130)

```bash
python3 -B run_inversion.py data/online/B_P01_n05.npz soft results/example \
  --config FROZEN.json --seconds 80
python3 -B astra_window_replay.py
python3 -B focus_diagnostics.py
```

[输入协议](INPUT_PROTOCOL_ZH.md)记录生成与来源、真值和留出字段以及离线计分的边界。[当轮合同](PROTOCOL_ZH.md)记录比较、成功定义和半环追加条件。[公开数值结果](results/metrics.csv)与[统计摘要](results/summary.json)可直接引用。
