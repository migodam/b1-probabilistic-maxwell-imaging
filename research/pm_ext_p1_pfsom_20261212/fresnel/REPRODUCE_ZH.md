# 从原始线性算子与合法观测复跑

见 [冻结约定](FREEZE_ZH.md)。原采集、独立标准校准、盲键生成方法见 [Geffrin–Sabouroux 数据集分包文档](../../port_maxwell_gpu_fresnel_20261207/refine/PACKETS_ZH.md)。原解算器和评分脚本分别位于 `research/port_maxwell_gpu_fresnel_20261207/refine/` 及 `research/port_maxwell_full_audit_remediation_20261211/`。需要 NumPy、SciPy、Matplotlib，C99 编译器可选。建议使用仓库的 `Gaussian/.venv_nn` Python 环境。

将原任务的 `online_verified/iop_processed` 放在 `.artifacts/port_maxwell_gpu_fresnel_20261207/` 下。在线只允许这套训练数据、标准件校准、预测几何键，以及从训练键再切出的单频角度训练包。原始 `raw` 中的 TwoCubes 与 CubeSpheres 四个官方 .exp 文件只由评分进程加载。画图时另外需要该原任务下 `colab_t4/fresnel_verified_sealed/iop_processed/{target-01,target-03}/dbim_continuation/material.npz`，以展示历史 T4 续推。不要清理父任务的目录。

在保持仓库相对路径的计算环境中启动。建议远端计算，仅把封存件带回评分端。任务输出位于 `.artifacts/pm_ext_p1_pfsom_20261212/fresnel/`。已经封存的同名训练任务会跳过，预测按频点续接。如需从头运行，使用独立空输出目录，保持原封存目录不变。

```bash
export PATH="$PWD/Gaussian/.venv_nn/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
D=research/pm_ext_p1_pfsom_20261212/fresnel
python3 "$D/verify.py"
python3 "$D/contract.py"
bash "$D/run.sh" target-01
bash "$D/run.sh" target-03
python3 "$D/first_step_audit.py"
```

启动这两件实物的脚本不需要 `raw` 或历史材料。已有所有封存件时，直接在评分端复算。

```bash
export PATH="$PWD/Gaussian/.venv_nn/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
D=research/pm_ext_p1_pfsom_20261212/fresnel
python3 "$D/score.py"
python3 "$D/receiver_components.py"
python3 "$D/tables.py"
python3 "$D/figures.py"
```

`verify.py` 用公开训练的三个源和 8³ 小网核对显式 SVD、投影、伴随、互易和原方程。它不产生实物性能分数。`first_step_audit.py` 只用公开的 CubeSpheres 7.25 GHz 训练波，以双精度接收 Gram 直接解检验首次辅助电流，不参与选取实物材料。`contract.py` 的命令行入口只做单独角度诊断分包。`fit.py` 通过原 `FresnelDBIM.fit` 或固定投影交替求解，把材料和同频 PP 训练预测保存到 `{main,angles}/target-*/{dbim,som,tsom}/training.npz`。同目录 `fit.json` 记录截止内选中的训练候选、调用次数、阶段轨迹和墙钟。求解时间从读取已准备的训练包起算，到优化器返回为止，包含未被采用的晚到试探。新进程装载库与写出收据在此范围之外。首次实跑是两件各占一个 CPU 进程，每进程一线程。不同设备与负载可能改变到达的迭代数和选中的候选。

`readout.py` 只用已封存的材料和预测键。频点分片 `p{24,48}_*.npz` 原子写入后再合并。最终 `prediction{24,48}.npz` 对应五列物理键与逐个复波，`readout{24,48}.json` 记录各频的原状态残差、用时和卷积数。24³ 用原 `FresnelDBIM.predict`，48³ 以相同 `FresnelPorts` 求解 36 个虚拟接收模式，分段构造原发射列并分别计算 TP 与校准所需的 PP 泄漏。带外之外没有 48³ 数据。预测时间按实际成功正演频点的墙钟之和统计，含装配与物理复核，频点文件读写和最后封装不计入该和。

内解的 BiCGSTAB 使用父轮原核和对角预条件，逐右端停止。原 FP64 卷积独立审计每一列，必要时调用父轮 CPU 复核求解器。为减小读出临时数组，`streamed.py` 的内迭代在各轴 FFT 前才补零、逆变换后马上截掉填充，`dyadic.c` 原地完成同一六分量张量乘法。每频首列与原 FP32 卷积直接对比，偏差超过 2×10⁻⁶ 或没有可用 C 编译器即沿用原实现。FP64 审计始终使用父轮 `AuditedCpuState.green`。临时 PR 历史由 Python 的任务专用临时目录自动回收。

`score.py` 必须先看到两件实物全部主对照和角度对照材料及复波的封存文件，才打开实测评分数据和名义几何。评分输出在本目录 `evidence/`，主结果为 `main.csv`，分组和逐频为 `waves.csv`，角度留出为 `angles.csv`，训练和停机为 `trajectory.csv`，旧 GPU 两种视图为 `reference_T4.csv`。额外的数据空间分解仅在全封存后运行，生成 `receiver_partition.csv` 与 `receiver_by_tone.csv`。


### 只续算 48³

有该臂的 `training.npz`、`fit.json` 和原校准及预测键即可启动。可按单件单方法迁移，模型输入无需任何留出复波。

```bash
D=research/pm_ext_p1_pfsom_20261212/fresnel
python3 -B "$D/readout.py" main target-01 dbim 48
python3 -B "$D/readout.py" main target-03 dbim 48
```

全部方法均在同一工作端封存时，也可调用 `bash "$D/resume48.sh"`，以一个低优先级线程逐件继续。`PAUSE48` 是任务输出根目录的本地暂停标志。在下一未完成频点开始前发现该标志，程序返回 75 并保留已有结果。迁移时不带暂停标志、本机编译件和临时目录。封存完成后，评分只需要各臂的训练材料、复波合并文件和对应 JSON。频点分片无需长期保留。

### Colab 迁移与独立 T4 重放

主表的 24³ 训练和粗网格读出在同一台 Apple M4 完成。48³ 读出的 SOM、FFT-TSOM 两组在该机完成，DBIM–LM 的两件固定材料在 Colab CPU 上正演。三种方法全部 18 个频点另用 Colab T4 的双精度卷积和独立批量迭代复算，逐个键与原 CPU 预测比较。设备复算不重新选择材料。

在已有合法预测键与训练封存的根目录执行 `python3 "$D/remote_readout.py" pack inputs.zip`。只在新的空工作目录解开此包，以保留原分数。包中不含测试实测复波或标称材料，包含允许的训练波、标尺、几何键和已封存预测材料。CPU 环境用 NumPy、SciPy，T4 另用与 CUDA 匹配的 CuPy。

```bash
D=research/pm_ext_p1_pfsom_20261212/fresnel
python3 -B "$D/remote_readout.py" run results.zip
python3 -B "$D/t4_readout.py" t4.zip
```

将 results.zip 内产生的收据和预测按相对路径带回评分端，保留历史 M4 小网证书。t4.zip 的 18 个按频率保存的复波放在评分端 `.artifacts/pm_ext_p1_pfsom_20261212/fresnel/t4/`，用 `python3 -B "$D/check_t4.py"` 核对所有预测。在 `score.py` 和 `check_t4.py` 均完成后执行 `python3 -B "$D/replay_tp.py"`，按官方 TP 文件的物理键独立重算 CPU 与 T4 带外分数，结果写入 [t4_scores.csv](evidence/t4_scores.csv)。T4 对各正演计时前后都同步设备，另记共享装配。CPU 的混合精度初解与 T4 的双精度直接重放都单独检查原方程。两种受检实现可能存在迭代误差。
