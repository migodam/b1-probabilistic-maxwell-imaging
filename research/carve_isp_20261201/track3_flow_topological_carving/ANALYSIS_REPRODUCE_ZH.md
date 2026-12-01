# Track 3 评分表与演化图复现

输入为运行结束的 `RUN.json` 及其逐臂 JSON / NPZ。运行和打分完成后，统计入口读取评分 CSV。演化图从原方程审计时保存的 incumbent 数组取图。请在项目根目录执行。

```sh
trial=.artifacts/carve_isp_20261201/track3_flow_topological_carving
py=Gaussian/.venv_nn/bin/python
run="$trial/results/screen_small"
out="$trial/verification/analysis_screen_small"

# 在线运行已封存，离线评分按对象顺序重放。
env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$py" -B "$trial/score_track3.py" --run "$run" --out "$out" --workers 1
"$py" -B "$trial/summarize_track3.py" \
  --scores screen="$out/scores.csv" --target a_td --target d_block \
  --split-cohort --out "$out/tables"
MPLCONFIGDIR="$trial/verification/.mplconfig" "$py" -B "$trial/plot_track3.py" \
  --run "$run" --scored "$out" --method a_td --out "$out/figures"
```

正式版将 `--scores` 换成已封存的各队列评分，例如重复传入 `--scores history=…/scores.csv`、`--scores large6=…/scores.csv`。一队列的多个文件各表示配对条件，可用相同队列名传入。同一文件中的观测 ID 必须唯一标识物理视图，且其方法共用网格、频率日程与预算。基线默认 Hard-CIE、Soft-CIE、NIE、SOM、DBIM。可重复传入 `--baseline` 指定筛选对照。筛选示例的两个目标仅用于复核工具。

## 表的读法

- `coverage.csv` 保存计划对象数、计划观测条件数、线上选中数、原方程复核后的已评分数、未完成与已花的 CPU／墙钟。达到预算的已选中端点仍可评分。失败类别保留在计划分母。
- `absolute.csv` 先在同一对象内平均有效条件，再对对象均值取中位数。适用、已评分、完全评分的分母均可复核。
- `paired.csv` 先匹配同一观测条件上的目标和对照，再在独立对象内平均有符号差。跨对象均等加权。误差类采用基线减目标，IoU、计数匹配和恢复率采用目标减基线。正值一律有利于目标。95% 区间按对象 bootstrap 10,000 次，固定随机种子。只有一件材料时区间为空。单个样本只完成部分条件时提供配对对象数与完整对象数。孔 IoU 在双方都没有孔时允许空值，另报孔数误差和计数匹配率。
- `paired_conditions.csv` 可从原评分逐配对重算结果。`STATS_INPUTS.json` 记录每个 CSV 的 SHA-256、目标、基线、随机种子及重采样次数。

## 图的读法

`carving_evolution.pdf` 固定展示 005 双环、016 开口内凹、R13 0021 稀疏双体。公共补偿由同一条轨迹的最后一个补偿 incumbent 给出。首刀和首次边界均为线上完成原方程审计、且成为 incumbent 的首个对应事件。若只试探或来不及完成，相关格保持空白。最终一列为离线粗网材料参考。每行显示相同的原 χ 色标，色标上限包含该行所有已展示状态和材料参考，不截高值。图中标签记录原审计序号和训练侧复场相对误差。

`unseen_ports.pdf` 单列已选端点的独立未见复场。观测和预测的实部、虚部使用该行同一有符号色标，残差幅值另标。R13 0021 没有归档独立未见端口，图保留该行空位。`FIGURE_SOURCES.json` 保存各图的输入路径、选点和色标，及未见场误差和通道数。图同时提供 PDF 和 PNG。

## 冻结确认图

正式图检查每个面板原有的 `ONLINE_SEAL.json` 及完整评分清单，随后才加载离线参考。各面板可分别运行。新对象按 ID 000、005、010 预选。图把共同补偿、D1 与 D2 各自的首个被接受孔／核、首次界面移动、线上端点和粗网真值放在同一行，一行只有一个 χ 色标。局部幅值更新按原审计名称保留。没有发生孔／核或界面事件时，对应格标为缺阶段。大型与实测图补入五个共同历史对照。Fresnel 没有像素真值。

另图在原掩码上画观测与两个端点的复场实部、虚部及误差。大型锚点沿用未见源，Fresnel 分开画未见源与接收，新对象画收发同时换角度的 128 个端口。每行实部和虚部共用相同有符号色标，两个端点的误差幅值共用另一尺度。评分行不具备合格独立预测时保留原因。

```sh
task=.artifacts/carve_isp_20261201/track3_flow_topological_carving
py=Gaussian/.venv_nn/bin/python
for panel in fresh large fresnel; do
  MPLCONFIGDIR="$task/verification/.mplconfig" "$py" -B "$task/plot_confirmation_track3.py" \
    --panel "$panel" --run "$task/results/confirm_$panel" \
    --scored "$task/results/confirm_score_$panel" --out "$task/figures/confirm_$panel"
done
```

每个输出目录含 `confirmation_material.{png,pdf}`、`confirmation_unseen_ports.{png,pdf}` 和 `FIGURE_SOURCES.json`。图源清单记录封存与评分文件的 SHA-256、审计序号、色标、实际通道数和独立复场预测文件的 SHA-256。

历史正反例由观察到的 D1 全图材料 NRMSE 最小值和最大值选定。绘图再验历史板的完整封存、原物理状态与离线覆盖。使用本文件上面的相同环境后执行。

```sh
"$py" -B "$task/plot_confirmation_track3.py" --panel history --run "$task/results/confirm_history" \
  --scored "$task/results/confirm_score_history" --out "$task/figures/confirm_history"
```
