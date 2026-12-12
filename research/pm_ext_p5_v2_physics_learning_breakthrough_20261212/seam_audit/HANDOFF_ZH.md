# 成对反事实的离线补偿复现

[结果与边界](REPORT_ZH.md) · [先验冻结](FREEZE_ZH.md) · [数学推导](THEORY_ZH.md) · [观测合同](../seam_panel/PROTOCOL_ZH.md) · [数值包文件清单](manifest.txt)

## 数据权限和顺序

本目录仅用于第五轮主组、母法和附属见证全部完成封存后的离线分析。六件新材料的主观测由 Sol 独立生成，来源和首次曝光边界见[采集说明](../seam_panel/DESIGN_ZH.md)。原始 Port–Maxwell 物理的署名来自母论文 V8，按文档记为 Zheng Huijie。Astra 提出附加假设、授权开库与裁决，Sol 实现本附加审计。这里使用了真实宿主、局部替换支撑、干净波和装配，禁止把任何字段回送到在线求解、训练或选择。

1. 2026 年 12 月 13 日 00:25:36，新加坡时间，固定[参数](freeze.json)和[约定](FREEZE_ZH.md)。
2. 收到 Astra 开放通知后，于 00:50:35 核对 `localfield/evidence/{seal,parent_seal,witness_seal}.json` 的 `complete=true` 并记录开放时点。执行器在运行中还逐件检查预注册的主组与母法两份完成标志。没有打开任何逆解。
3. 先用 `seam_panel/vault` 里每物体的 `x_fine`、`cf_x_fine`、`delta_x`、`roi_mask`、`tolerance`、`coded_clean`、`cf_coded_clean`，在实际装配的四个拟合频点做最多三次受限更新。程序保留全部试步，可行域只允许宿主变动。此阶段没有读入 H1 或 H2 标签，物理算子仍按原合同解 18 个开路右端。
4. 六件全部锁定后，另写 `fit_seal.json`。再读两态留出标签、噪声标准差与差向量，计算 H1 和 4.60 GHz H2 读出。`waves` 目录所有读数完成后，才统计、绘图和复算。热噪声的两种档位不参与补偿。
5. 冷启动复算用同一全波求解器重解已锁定终态五频，以独立的 16 阶端口加载方程核验波形，并用另一套实数拼接和缩放互补误差函数核对等先验二择一错误率。复算没有改变任何补偿候选。

## 环境与命令

从项目根目录运行。原设计 `.artifacts/port_maxwell_highres_3d_benchmark_20261211/legal/design.npz` 可从[已有数值包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-physics-learning-20261212)恢复。新观测按[六件清单](../seam_panel/manifest.txt)放到本轮 `.artifacts` 目录的 `seam_panel`，补偿结果按[本目录清单](manifest.txt)放到同层 `seam_audit`。复核统计和误差图只用补偿输出及原封存文件。统一灰度切片另读主态和宿主标签，各步骤均不加载逆解。`check_algebra.py` 只用随机小矩阵。

```sh
name=pm_ext_p5_v2_physics_learning_breakthrough_20261212
U=research/$name
S=$U/seam_audit
J=.artifacts/$name
G=$J/seam_audit
PY=Gaussian/.venv_nn/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 19 "$PY" -B "$S/check_algebra.py"
nice -n 19 "$PY" -B "$S/summarize.py"
nice -n 19 "$PY" -B "$S/figure.py"
nice -n 19 "$PY" -B "$S/slices.py"
```

全新复算请在单独的项目副本中进行，保留原封存标志和原始输入，不复制已有的 `seam_audit` 输出目录。主进程默认按实际生成时的 Apple MPS 环境运行。`--released-at` 记录本组实际开放时点，不能用于绕过其他未开放的材料或实验。

```sh
mkdir "$G" &&
nice -n 19 "$PY" -B -u "$S/run.py" --released-at "2026-12-13T00:50:35+08:00" > "$G/run.log" 2>&1 &&
nice -n 19 "$PY" -B "$S/summarize.py" &&
nice -n 19 "$PY" -B "$S/figure.py" &&
nice -n 19 "$PY" -B "$S/slices.py" &&
nice -n 19 "$PY" -B -u "$S/verify_results.py" > "$G/replication.log" 2>&1 &&
nice -n 19 "$PY" -B "$S/summarize.py"
```

如遇进程中断，在原始复算目录追加日志，同一脚本跳过已写齐的材料并把额外进程回执按序保留。必须使用同一冻结合同。跨硬件可能存在舍入和执行时间差异，需重新核查字段、原方程残差及全波下降轨迹。

## 文件及轴定义

- `fit/seamNN.npz` 的 `free` 为 C 序自由体素下标。`trajectory` 是含原宿主的接受序列，`trials`、`trial_fit` 保存所有尝试的材料与带内上三角复波。`initial_s`、`first_s`、`final_s` 为四个拟合频点的 18×18 开路场端口读出。`dz_first`、`dz_final` 为在原宿主上作首步和终态总改动的方向阻抗导数，保留 18 行和前 16 激励列。
- `fit/seamNN.json` 给出活动集、后备优化和终止原因，完整保留每一步试探及逐列原方程回执。`fit_seal.json` 是本附加审计六条带内轨迹的封存凭据。
- `waves/seamNN.npz` 用 `阶段_通道` 作为键。阶段为 `base`、`linear`、`first`、`linear_final`、`final`，另有 `target` 和 `replay`。通道为 `fit`、`h1`、`h2`，独立复数长度为 960、768、240。所有数组均为干净波。`waves/seamNN.json` 记录留出阶段原方程和时间。
- `run_*.json` 及 `run.log` 是执行与限速凭据。`replication.json` 和 `replication.log` 是独立复算记录。[逐次试步](steps.csv)和[逐个场状态](states.csv)用于核对带内筛选与精度。[材料表](materials.csv)每件一行。[一致性表](consistency.csv)区分同态重解差与非线性余量。[完整误差表](distances.csv)保留 6 件 × 2 档 × 5 组键 × 5 种读出，共 300 行。
- `held` 指 H1 与 H2 联合，`joint` 指拟合、H1、H2 三组合并。`bayes` 为已知两个固定候选和装配时的理想等先验错误率，极小时可数值下溢。请同时报告 `log10_bayes`，不要将浮点零写成严格零概率。
