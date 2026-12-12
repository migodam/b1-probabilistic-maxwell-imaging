# 闭腔 B2 复现与数据字典

本目录是可独立运行的 B 分支。以下命令在项目根目录执行。无参数时等同 `replay`。

```sh
B=research/pm_ext_p4_v2_adaptive_norm_bae_20261212/b
sh "$B/run_b.sh" replay
sh "$B/run_b.sh" figures
sh "$B/run_b.sh" stage
sh "$B/run_b.sh" full --workers 1
```

Windows 或没有 POSIX shell 时直接运行 `python research/pm_ext_p4_v2_adaptive_norm_bae_20261212/b/reproduce.py full --workers 1`。各项功能相同。全量命令默认一个进程，可改为二至三个，每进程限制一条 BLAS 线程。在线和复核均用 CPU。可加 `--without-plots` 省去绘图。shell 入口优先使用 `PYTHON` 指向的解释器，否则尝试项目的 Gaussian 环境或路径中的 python3。

- `replay` 仅需 Python 和 NumPy，从本目录交付的 [数组](b_arrays.npz)、[逐件表](b_objects.csv)、[完整轨迹](b_progress.csv)、[物理审计](b_audit.csv)、[局部几何](b_geometry.csv)、[观测清单](b_observations.csv)及[汇总](b_summary.csv)独立核对 504 行。无需母工程或联网。复算覆盖材料连续误差、体积、校准相位、训练及留出波、符号检验、配对风险比、截止时刻、准确表征等值检查。
- `figures` 追加 Matplotlib，直接重建全部矢量图。设置 `B2_RESULTS` 后，前两项读写指定的表与数组目录。可设 `B2_PREVIEW` 为另外的 PNG 预览目录。
- `stage` 校验 22 个上游文件，再将生成与评分、在线求解分别复制到独立工作树。清单见 [来源及角色](b_inputs.csv) 和 [长度与 SHA-256](b_input_hashes.csv)。建议从随附复现包恢复这些相对路径。也可用母 [E 修复包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-full-audit-20261211)、[高 Q 腔体包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209)、[矢量腔体先导](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-vector-pilot-20261206)对应版本及源码。高 Q 几何动态引用 `pilot_yee.py` 与 `pilot_vec_cavity.py`。两者均已列入。新目录中需同时放本分支代码及清单。
- `full` 包括 `stage`，继而重新运行两组独立开发、离线采集、新的 216 次主拟合及 36 次八时延消融、物理重算及独立留出评分、12 个母入口复核、配对表、阵列核验和绘图。原始 3 GHz 仪表波由存档取得，从新频率生成开始完整再算。默认输出根为 `.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/b/replicate`，由 `B2_OUT` 指定新的空目录可独立重启。已算端点按文件名恢复，代码或依据更改时须使用新目录，避免混合结果。最终证据在输出根下的 `offline/.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/b/results`。复算不会覆盖本目录原表。

## 软件与硬件

原 3 GHz 包来自母文 E。新采集在 Windows、Python 3.10.9、NumPy 2.2.6、SciPy 1.15.3 下生成。全部正式配对求解和留出评分使用同一 Linux x86-64 实例的 CPU，Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、threadpoolctl 3.8.0。设备补算和两台机器的分工见[调度记录](DISPATCH_ZH.md)。制图及独立验证用 Python 3.13.13、NumPy 2.5.3、Matplotlib 3.11.1。完整再算的独立 Python 环境可选下列版本。

```sh
python3.13 -m venv .venv-b2
.venv-b2/bin/python -m pip install numpy==2.4.6 scipy==1.16.3 threadpoolctl==3.8.0 matplotlib==3.11.1
PYTHON=.venv-b2/bin/python sh "$B/run_b.sh" full --workers 1
```

工作副本中的旧版 NumPy 上三角下标兼容 Python 3.10。母代码的 `import skrf` 只用于未调用的 Touchstone 文件读写，工作副本显式允许此包缺席。原始父文件和射频矩阵函数保持不变。若直接在母工程逐脚本执行，另需 scikit-rf，可用母环境 2.3.0。不同 BLAS、SciPy 或并发负载可能影响 LSMR 轨迹与前缀时钟。完整重算能重新检查主张，精确复查本轮发布数值请用 `replay`。核心程序不访问网络。

## 隔离和封存

1. [开发几何](dev.py) 和 [先验抽样](hardware_dev.py) 只读公开电路、几何及独立开发材料。[采集器](generate.py) 只从父封存件抽取生成所需键，不取 H1、H2 及评分标签。母 E 3 GHz 分别使用 `paired_16`、`switch_error_16` 和统一负时谐包。其余两训练频在同一闭腔与 12³ 材料上重新生成。
2. 每次主求解仅接收一个匿名 token 的 NPZ。完整归档在 `.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/b` 下。其 `legal/00.npz` 至 `legal/17.npz` 为合法输入，含三频背景标准、原目标波、码本、主动口、公开表征、空场及标尺。切片在任何校准或目标操作前完成。三频顺序固定为 3.00、2.94、3.06 GHz。模型统一预构造。在线工作树只保留父源码和公开几何及这些包，原 XINAN 公开合同中另含父观测名称列表，但无本轮 token 对应表，计算只取几何键。在线脚本不在不同包之间估计误差分布。
3. [求解](run.py)、[结构模型](structured.py)和[仅八相位消融](delay8.py)对同一数据分别执行固定估计。归档 `fit/*.npz` 含逐端点 6³ 材料、预测波、校正表、已知时间截断下的候选、目标轨迹与停止回执。归档 `seal.json` 和 `seal8.json` 表示主、补充两组均已通过形状、有限性、被动性及范围校验。一次完整复算可直接顺序运行。实际分组过程另由 [shard.py](shard.py) 保留，分组不参与算法。
4. [评分器](score.py) 在独立目录检查两个封存记录和全部 252 组输出后，才读 `vault/` 内的注入真值和 token 映射以及父封存件的两组留出。重复物理求解，核对训练波和 S，验证被动性、状态残差及参考面等价。局部几何由 [geometry_check.py](geometry_check.py) 用法定初值重新计算。独立校验见 [b_replay.py](b_replay.py)。[b_tables.py](b_tables.py) 用评分表生成衍生表，若需复算旧机器差异，把 `B2_CROSS_DIR` 指向含 `xinan_complete/` 与 `interrupted/` 的归档目录。
5. [母入口核验](parent_check.py) 在主评分后直接运行父 E 的 `bridge.fit_arm`，给出 [12 个端点](b_parent_check.csv) 的同机相对差、原母文存档、标尺、计时和停止原因。它不向求解端返还信息。
6. 额外的[单包验证](chamber_test.py)调用上层 `engine.py`，只用于确认统一命令行接口。完整复算无需该上层文件。原项目中恢复归档及上层脚本后，执行 `python "$B/chamber_test.py"` 即可对 token 07 做单频对照。它在临时目录中建立独立输出，比较材料、S、训练波及校正表。该可选自检在工作目录生成单次核对记录。

## 证据的维度与单位

- [b_objects.csv](b_objects.csv) 一行对应 token、频率数、估计器和预算。同一材料的 3 个误差条件、2 个频率子集、7 个方法和 2 个预算全部配对。主基数为 6。原观测 ID 和衍生 ID 同时列出。两组共同留出只有一套，未用于更新、重启或筛选。
- [b_arrays.npz](b_arrays.npz) 采用无 pickle 数值与字符串数组。`key` 格式为 `token:F:arm:wc`，末位 0 指主端点，1 指截止前另一个有效估计。同一状态在两种预算复用相同键。以 `key` 关联 `i,x,h1,h2,S,prediction,gamma`。其中三个多频矩阵 `S,prediction,gamma` 的频率轴长度统一为 3，单频行只读第 0 项。索引 `i` 连接同一物体的 `truth,truth_fine,h1_raw,h2_raw,h1_clean,h2_clean,target_raw,target_clean,gamma_true`。表征原值按 token 存在 `gamma_declared_by_token`。`estimated_phase` 只在共享场景且逐件表中 `tau_rms_deg` 非空时有物理意义，单位为 3 GHz 的弧度。
- 波误差按复 RMS 归一，H1 取母新探头的独立采样向量，H2 取 3.36 GHz 新码本的矩阵上三角。两者共同复噪声标尺 $2\times10^{-4}$。训练各频按自身的热噪复标尺归一再合并。拟合权另计模型差。全部指标保留无噪和带噪两项，主判据只用带噪留出及 6³ 材料。
- [b_progress.csv](b_progress.csv) 每次求值登记包含先验的总代价、纯数据代价、相对时刻、雅可比是否被接纳及截止内最优候选。[b_time.csv](b_time.csv) 给出每方法每频率集合的统计。拟合秒数从五标准拟合与合法初值几何开始，包含所有材料迭代。装配在工作进程中复用，`setup_s` 独立记录。主队列六法共用装配与先导，方法账本向每臂计完整前处理，故相加大于实际进程总量。[b_cost.json](b_cost.json) 含分组经过时间、采集和离线复核费用。完整轨迹及前缀在同一次实际运行取得。
