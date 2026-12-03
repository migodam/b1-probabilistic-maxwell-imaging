# 从原附件和存档观测复现

主实验使用 Apple Silicon Mac mini M4、Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1、Accelerate，全部 BLAS/FFT 运算每进程单线程。Phase 0 使用原包匹配的 Python 3.12 独立环境和依赖锁。原附件留在用户提供位置。原包输入、再执行和差分审计详见 [Phase 0](phase0/REPRODUCE.md)。

## 取回输入及运行

在 Inv_SLAM 工作区根目录使用已有环境。独立复现可从父项目 Release 取相同测量、私有评分数组（合成数据）和原生 CIE 检查点。将打包的 tm_scattering_pathology_20261202 文件夹放入 research，使研究目录并列。原 ZIP 是 Phase 0 的用户附件，现有证据包保留其哈希和可重复执行脚本。[父观测及 96² 解](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tm-scattering-pathology-20261202) · [本轮代码及证据](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/laplacian-som-decisive-20261203)

    export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    study=research/laplacian_som_decisive_20261203
    inv_python=Gaussian/.venv_nn/bin/python
    "$inv_python" -B "$study/phase1/mechanism.py" --workers 3
    "$inv_python" -B "$study/phase1/online.py" --workers 3
    "$inv_python" -B "$study/phase1/online.py" --ablations --workers 2
    "$inv_python" -B "$study/phase1/online.py" --steps 200 --workers 3
    "$inv_python" -B "$study/phase1/audit_arrays.py" --workers 2
    "$inv_python" -B "$study/independent_audit/run.py" --workers 2
    "$inv_python" -B "$study/phase1/summarize.py"

物理切线从 [Phase 1C 复现](phase1c/REPRODUCE.md) 单独运行。主 numpy/scipy 环境可用项目现有环境，或复现上面三项版本。项目路径差异时设置 inv_python 指向已准备环境的解释器。不需要 CUDA。阶段工时见各批完成 JSON。Phase 0 种子、reduced objective 的差分方向及物体 bootstrap 采用 20261203。新增 2% 数据复用父试验的标准复高斯方向和相应精确复场。父种子为 2026120201–2026120206。

## 结果定位

|结果|路径|
|---|---|
|真材料、实际轨迹、秩及消融结果|[MECHANISM.csv](results/MECHANISM.csv) 与 [SCHUR_DIAGNOSTICS.csv](results/SCHUR_DIAGNOSTICS.csv)|
|正式主设定和全日程敏感性复算|[60 步评分](results/ONLINE_SCORED.csv) · [200 步评分](results/ONLINE_200_SCORED.csv) · [在线消融](results/ONLINE_ABLATIONS.csv)|
|两网格及幅度控制的实际公开输入|results/observations 目录，随核心证据包保存|
|实际完整迭代数组|results/online、online_200、online_ablations。NPZ 保存所有外步材料、每 10 步 J 和共同预算候选所需的原频训练复场。|
|原生每步粗电流与掩码|results/native_trace。每阶段保存原生 Fourier mask、β 和在同张成空间正交坐标的真实电流，按 J=Jd+Q_c z_c 恢复。材料、目标、逐源权重同步，另核对原档位级材料和本轮检查点电流。|
|数值和独立复场|[精确算法交叉核验](results/ARRAY_AUDIT.json) · [96² 单独打分](independent_audit/RESULTS.csv) · [切线原始记录](phase1c/REPRODUCE.md)|
|实际运行资源|[按物体、条件和臂逐行成本](results/ONLINE_SCORED.csv) · [进程 RSS 样本](results/RESOURCE_PROBE.json)|

轨迹、离线原始评分和源码分开放入 Release 核心包及状态包。计时不追求跨设备复现数值。候选可能在共同时间窗内只付得起空气状态，记在逐例选点表。无共同候选时分母保留相应空缺。版本保持同机线程和候选审核间隔，比较工作量时也核查是否走到了同一阶段。原包验证、主片段、独立复解、Neon/Astra 审阅分开列账。
