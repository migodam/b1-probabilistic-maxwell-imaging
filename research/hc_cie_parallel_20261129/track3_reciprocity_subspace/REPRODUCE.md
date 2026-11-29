# Track 3 复现

在 Inv_SLAM 根目录使用 Python 3.13、NumPy 2.5.3、SciPy 1.18.1 和 Matplotlib 3.11.1。本轮用 Mac mini 上的 Accelerate，每进程限制为一个 BLAS 线程。反演需要训练目录中的 E、S、Y、掩码、网格和波数，无需原论文目录。重造输入时按各输入说明取得本地档案或原始采集。

已制备的合成输入可直接解压到代码同级的 data/synthetic。独立 Python 3.13 环境可安装 [配套依赖](requirements.txt) 并把下面的 PY 改为该解释器。只有从原件重造数据时才需要本地研究算子和历史档案。原暗室数据按采集方取得。

~~~bash
TRACK="$PWD/.artifacts/hc_cie_parallel_20261129/track3_reciprocity_subspace"
PY=Gaussian/.venv_nn/bin/python
"$PY" -B "$TRACK/prepare_synthetic.py"
"$PY" -B "$TRACK/prepare_measured.py"
~~~

[合成细网正演、档案与观测 ID](SYNTHETIC_INPUTS.md) · [原暗室文件、照明校准和拆分规则](MEASURED_INPUTS.md)

## 训练和封存

使用新目录重跑，避免复用别的预算的结果。程序每个独立观测和初值以可复现的轮转顺序完成四臂。训练虚拟端口以布尔掩码排除。audit_scale.py 检查物理、正交投影、三分解和方程谱，全程不打开评估场或标签。

~~~bash
REPLAY="$TRACK/replay"
"$PY" -B "$TRACK/audit_scale.py" --out "$REPLAY/operators"
"$PY" -B "$TRACK/run_track3.py" --domain synthetic --out "$REPLAY/runs" --workers 5
"$PY" -B "$TRACK/run_track3.py" --domain measured --out "$REPLAY/runs" --workers 2
"$PY" -B "$TRACK/seal_runs.py" --runs "$REPLAY/runs" --out "$REPLAY/seal.json"
~~~

## 离线评分

封存包含每个预定运行的结果或失败回执。优胜材料已由训练原物理目标选定。评分器核验封存后打开独立评估目录，从原物理正演预测留出复场。共同时间前缀只参照各臂在该时刻已付费且原物理审计完成的候选。

~~~bash
"$PY" -B "$TRACK/score_track3.py" --runs "$REPLAY/runs" --seal "$REPLAY/seal.json" \
  --out "$REPLAY/scores" --workers 2 --synthetic-floor
"$PY" -B "$TRACK/check_currents.py" --runs "$REPLAY/runs" --seal "$REPLAY/seal.json" \
  --out "$REPLAY/operators"
"$PY" -B "$TRACK/analyze_mechanism.py" --scores "$REPLAY/scores" \
  --out "$REPLAY/operators/mechanism_summary.json"
"$PY" -B "$TRACK/make_figures.py" --scores "$REPLAY/scores" --runs "$REPLAY/runs" \
  --scale-audits "$REPLAY/operators/scale_audits.json" --out "$REPLAY/figures"
~~~

主表在 scores 下。scores.csv 包含四种取解口径，checkpoints.csv 保留逐审计点材料分数，pairs.csv 可逐观测重算因果对照，aggregate.csv 与 leave_one_out.csv 均以独立形状或实物配置分组，basin.csv 保留五初值的分母，timing.csv 与 status.csv 记录完整计费。runs 下的每条回执含候选材料轨迹、终点、最优候选及两个辅助电流端点。原暗室数据及派生端口、预报复数组在本地保存。

[冻结合同](SOLVER_FREEZE.md) · [原投影器与实验约束](vendor/contract_reference.json)
