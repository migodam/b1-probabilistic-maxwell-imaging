# 十二件三臂扫频复算

[试验协议](FREEZE_ZH.md) · [推导和选择规则](METHODS_ZH.md) · [逐件评分](results/paired.csv) · [全部输入 ID](results/views.csv)

目录保持 Inv_SLAM 的相对布局。主要拟合在独占 CPU 环境上完成，Python 3.13、NumPy 2.4.6、SciPy 1.16.3、Matplotlib 3.10.0、scikit-rf 2.3.0。运行环境见 [requirements.txt](requirements.txt)。每个任务仅用一个 BLAS 线程。原机器使用两个并发进程，脚本本地默认一个进程。评分和作图另用 Mac 的 Python 3.13、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2 环境。异机极点重新定位、数值正实修复与 AICc 可能使选阶改变。

## 只复核公开结果

从项目根目录执行。把本轮证据包解到其相对目录。`WORK` 默认取 `.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/freq`。只需 `pred/`、`vault/` 和 `closed.json` 即可评分。

~~~sh
D=research/pm_ext_p4_v2_adaptive_norm_bae_20261212/freq
export PYTHON=python3
sh "$D/run.sh" score
~~~

`score.py` 检查整批封存后读取真值。`verify.py` 用复数能量独立核算最大导纳、三条 X 波及平方误差，并检验无触发路径与同先验控制逐值相同。若本机另有 P8 原估计，则追加数值差异检查。原审计归档图表存在时，`holdout_check.py` 还通过外载独立节点印章和直接矩阵逆复算 X1–X3，核验所存导纳与留出波的一致性。`plots.py` 只从逐件表和汇总表写三个 SVG。若要另存结果，可设 `PM_V2_FREQ_TABLES`，SVG 存于该目录的上一级。

## 从匿名原波重跑

提供本轮 `inputs/ab` 和 `inputs/c` 时无须恢复早期数十套采集档案。`ab` 按同一轮 A/B 输入存合法前缀与候选，`c` 只提供随机编号和当前 C 波。拟合不应读取 `vault/`。将预测取回后再合入同一输入批次的评分库。

~~~sh
D=research/pm_ext_p4_v2_adaptive_norm_bae_20261212/freq
SOURCE="$PWD/.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/freq"
export PM_V2_FREQ_RUN="$PWD/.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/freq_replay"
export PM_V2_FREQ_TABLES="$PM_V2_FREQ_RUN/results"
mkdir -p "$PM_V2_FREQ_RUN"
cp -R "$SOURCE/inputs" "$PM_V2_FREQ_RUN/"
sh "$D/run.sh" fit
cp -R "$SOURCE/vault" "$PM_V2_FREQ_RUN/"
sh "$D/run.sh" score
~~~

拟合所需的父目录均相对于 research。`pm_ext_p4_noise_norm_bae_20261212/c_freq/` 下需 `freq_paths.py` 和 `inverse.py`。`pm_ext_p8_causal_loewner_debye_20261212/` 下需 `a_vf.py`。`port_maxwell_regime3_dispersive_closure_20261209/` 下需 `branch_history.py` 和 `branch_model.py`。`port_maxwell_hardware_bench_20261209/` 下需 `bench.py`、`calibration.py`、`circuit_twin.py`、`simulate.py`、`touchstone_io.py`。`check_mechanism.py` 在虚拟随机矩阵上检验相位旋转、位移符号、缺失端点和零假设。`front_v2.py` 以 48 个配对校准输入计算公共因子。`infer.py` 逐条训练，对 120×9 组导纳和外载复波完成尺寸检查并封存。中断时在输入与脚本均未改变的同一目录重新执行 fit，沿用已写完的候选。已封存目录不可作为新拟合输出。

## 从父研究重新构造输入

在有历史母数据的项目根目录，将 `PM_V2_FREQ_RUN` 指到另一个空目录，运行 `sh "$D/run.sh" generate` 或 `sh "$D/run.sh" full`。前者只生成匿名输入和隔离计分文件，后者从生成直到评分。`prepare.py` 复用 P8 的 `A_FREEZE_ZH.md`、`evidence/repeat_sources.csv`、`.artifacts/pm_ext_p8_causal_loewner_debye_20261212/repeat/legal`，审计 B 的 `b_regime3/cases/<ID>/{raw,matched}.npz`，Regime III 的 `branch_noise_*_1x.npz` 和 P4 首轮 `c_freq/{in,pred}` 的训练波、有效掩码与 B 根。候选来自 A/B 枚举，不传送其 C 见证选支或任何联合估计。`vault/labels.json` 保存匿名与母 ID 对照、频移方向和注入频格。`vault/{i}.npz` 为裸导纳、背景、未见 X 波。只有生成器与评分器可读这些离线字段。

## 保存结构

每个 `pred/<ID>.npz` 含各方法的 `方法名_q` 和 `方法名_X`，形状分别为 141×n×n 及 3×141×n×n。另有相位检查、位移分数、候选、审计前有理解、停因和时间。相应 JSON 逐阶记录无源修复、原波 SSE、选择和预算。`front_s`、`fit_s`、`held_s` 各为墙钟和进程 CPU 秒，不重复计费磁盘写入；同一校准因子跨干预复用，但独立方法的账单均计该前置步骤。`all_seconds` 是当前匿名波全部后端共享执行的实际时间，含前端缓存读取，不含该缓存的计算和写盘。P8 之前已完成的 B 候选枚举、部分图表标定不计入新增开销。`cache/` 为可重建因子，`mpl/` 与 PNG 为可再生预览，不需上传。

## 单包接口与谱形检查

从同一批输入中选按编号升序首个两端口包，把它及同一 A/B 前缀传给上层 [engine.py](../engine.py)。只在重放的空输出目录、已有封存结果和输入时运行以下命令。若已有 `broad.npz` 和 `broad.json`，省略第一条。第二条也由 `run.sh score` 自动调用。第一条真实执行的参数、入口源码摘要及时间记录在 `broad.json`，第二条核对 Q、X 和逐格判定。

~~~sh
"$PYTHON" -B "$D/single_check.py" run
"$PYTHON" -B "$D/single_check.py"
~~~

[resonance.py](resonance.py) 从封存后数据复算逐件曲率峰、最坏误差频格和缺失端点标志。四件陷波或通带的错频加两格跳相条件统一入图。此步骤只供物理解读，不参与推断。SVG 与表格都由同一评分入口生成。

## 父结果对照的额外证据

[verify.py](verify.py) 从 `.artifacts/pm_ext_p8_causal_loewner_debye_20261212/` 读取 12 份 `a/scores/*.npz`、36 份 `repeat/predictions/*.npz`，以及对应的 `a/extended/*.json` 和 `repeat/extended/*.json`。这四组文件分别给出旧导纳与旧阶数评分，生成 [parent_check.csv](results/parent_check.csv) 和 [parent_order.csv](results/parent_order.csv)。[holdout_check.py](holdout_check.py) 使用审计 B 的 `b_regime3/cases/<source>/matched.npz` 中图表、已知锚和表征板。18 个唯一 source 对应 [views.csv](results/views.csv) 中 `chart_cached=True` 的行。以上父证据都缺失时仍可复算主结果、四张 SVG 及本轮数组评分。

单包验证对应本次源码和本次封存输出。在空路径重放，先保留已归档的同名结果。原参数如下。

~~~sh
P=research/pm_ext_p4_v2_adaptive_norm_bae_20261212
T=.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/freq
python "$P/engine.py" "$T/inputs/c/073546a891005f35e5bb.npz" "$T/broad.npz" --ab-dir "$T/inputs/ab"
~~~
