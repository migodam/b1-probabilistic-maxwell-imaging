# 实测复现与证据路径

[冻结设计](FREEZE_ZH.md) · [推导和假设](THEORY_ZH.md) · [结果与限制](REPORT_ZH.md)

## 复算需要什么

- 使用 Python 3.10 以上、NumPy、SciPy、PyTorch 和带 AsinhNorm 的 Matplotlib。主入口 [pair.py](pair.py) 与闭腔共享 [implicit.py](../implicit.py)。绘图只需要已经评分的四组重建与汇总表。独立核查历史原值依赖[历史 24³ 评分表](../../port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv)。
- 实测来自 Geffrin 和 Sabouroux 的 [IOP 2009 采集论文](https://doi.org/10.1088/0266-5611/25/2/024001) 和 [IOP 数据页](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/data)。原始文件由发布方提供，复现材料保留预测和通道几何键。
- 依赖项目原 [Fresnel 分包](../../port_maxwell_gpu_fresnel_20261207/fresnel_split.py)、[离散端口与键检查](../../port_maxwell_gpu_fresnel_20261207/refine/fresnel_dbim.py)、[核与 FFT](../../port_maxwell_gpu_fresnel_20261207/refine/kernel3.py)、[名义几何](../../port_maxwell_gpu_fresnel_20261207/refine/fresnel_geometry_score.py) 及 [V8 审计链评分器](../../port_maxwell_full_audit_remediation_20261211/d_fresnel_audit.py)。历史 TwoSpheres 响应作为[现成标准仪器参数](../../port_maxwell_gpu_fresnel_20261207/refine/evidence/twospheres_iop_processed.json)共享。第三方复算该文件可用 [treams 双球标定](../../port_maxwell_gpu_fresnel_20261207/refine/twospheres_calibrate.py)。

## 从已有数据或归档恢复

在仓库根执行。下列 `D` 指向本轮预测，原项目观测位于 `.artifacts/port_maxwell_gpu_fresnel_20261207/`，拟合包来自其 `online_verified/iop_processed`，评分使用其 `raw/*.exp`。复算归档时省略 pair.py 这行。需要新计时就把 D 换成另一个空目录。计算按完整拟合收据跳过已完成的臂，混入不同实现或数据会使比较无效。

```bash
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
P="$U/fresnel"
D=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel
PY=Gaussian/.venv_nn/bin/python
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 10 "$PY" -B -u "$P/pair.py" --work "$D" --device cpu
"$PY" -B "$P/score.py" --work "$D" --out "$D/tables"
"$PY" -B "$P/paired.py" --work "$D" --out "$D/tables"
"$PY" -B "$P/verify.py" --work "$D" --out "$D/tables"
"$PY" -B "$P/figures.py" --report "$D/tables"
```

若从 [IOP 数据页](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/data) 重建原始资料，令 `R` 为独立工作目录，将两极化、四件物体的八个原始文件放在 `$R/raw/`。分包脚本按原合同一次读全套，目标预测在分包后只使用两个匿名 ID。目标实测的完整复波只由分包端和解封后的复算使用。以下命令与上文共享 P、PY 等变量。

```bash
R=.artifacts/p5v2_fresnel_iop_replay
OLD=research/port_maxwell_gpu_fresnel_20261207
"$PY" -B "$OLD/fresnel_split.py" --raw "$R/raw" --audit "$R/split.json" \
  --online "$R/online" --vault "$R/scorer" --observation iop_processed
cp "$OLD/refine/evidence/twospheres_iop_processed.json" "$R/online/calibration.json"
nice -n 10 "$PY" -B -u "$P/pair.py" --device cpu --online "$R/online" --work "$R/sealed"
"$PY" -B "$P/score.py" --work "$R/sealed" --vault "$R" --out "$R/results"
"$PY" -B "$P/paired.py" --work "$R/sealed" --vault "$R" --out "$R/results"
"$PY" -B "$P/verify.py" --work "$R/sealed" --online "$R/online" --out "$R/results"
"$PY" -B "$P/figures.py" --report "$R/results"
```

[packet.py](packet.py) 可为独立设备按白名单另建仅含拟合输入的私有包。指定输出 ZIP，另可指定 `--online`。它只带两个匿名拟合包、无观测值的预测几何、校准和四个代码文件，仅在有权处理测量子集的环境使用。CUDA 路径需要与设备兼容的 CuPy 和 PyTorch。命令将 `--device cpu` 改成 `--device cuda` 并指定 `--online online --work sealed`。跨设备重跑时从头重建全部四臂。

## 哪些记录支撑判断

1. 每个目标的 C、B 路径均保留 `coarse.npz`、`stepNN.npz`、`fit.npz`、`fit.json`。其中 24³ 第 0 步是空气，首个接纳通常是低频预热种子。只在 13 频全部完成、同步并且原始损失和数据误差都下降后才向接纳序列写点。末次写入时钟和全部试探时钟分列。阶段单独记最大逐模式残差、LU、修正 RHS、收发 RHS、Jacobian 运算。时限后的残余工作不能占用接纳名额。
2. 读出生成逐目标、逐臂的 `heldNN.npz` 和 `sealed.json`，完成全部四臂后才写 `all_sealed.json`。[score.py](score.py) 在访问任何 .exp 前检查完整性、预算和物理资格，再用原审计器以五列键联合评分。主结果是 `selection=primary`。`common` 只用于判断两条路径完成步数的影响。名义材料来源于公开几何，不能当作逐体元实测标签。
3. [verify.py](verify.py) 在 7.50 GHz 用母 FFT 重查完整 24³ 原状态，展开体电流重新通过原端口算子得到 PP、TP。另在独立生成的稀疏网格中检查新进坐标的中心差分和实内积伴随。时钟不并入求解。
4. [figures.py](figures.py) 绘出逐物同色标正交切片、同视角等值面和实测跨极化分频对照。显示体素原值，体素中心格上的等值面使用四面体线性插值，边界外补空气。分割分数在原体素上计算。
5. [汇总](summary.csv)、[复波逐频](waves.csv)、[体积与三切面](material.csv)、[区域偏差](regions.csv)、[配对变化分解](wave_change.csv)、[共同步数轨迹](path_change.csv)、[完整成本](costs.csv)、[接纳轨迹](accepted.csv)、[近端拟合与滤波](inr.csv)、[物理复核](verification.csv) 和 [三维数组](maps.npz) 可独立阅读。数组后缀 gt 表示名义材料，C 和 B 表示两臂主终点，common 表示共同接纳序号，idx 和 mm 为切面。各数组按 x、y、z 排列，位置单位为毫米。
6. [paired.py](paired.py) 在上述评分之后，对已封存材料和预测作[历史精确值对照](historical.csv)和[剔除敏感度分析](sensitivity.csv)。[方向表](direction_blocks.csv)中的 block 分别为发射方位角、接收方位角或 MHz 频率，发射另用 tx_polar_deg 区分极角。contribution 是组内 C 减 B 的误差能量差除以全部带外 TP 实测能量，沿同一分组加总可还原合并误差平方差。每行的 delete_C_minus_B_pp 由删去该组后的复波独立重算，单位为百分点。该分析未产生新候选或选择任何超参。

## 正式运行环境与先导诊断的区别

正式工作在一个独立 Colab CPU 会话内串行执行。使用上述白名单包，此包只带求解代码、两个匿名拟合子集、几何键与校准。解压后可在相同目录层级按下列命令重放。

```bash
python -B -u research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel/pair.py \
  --device cpu --online online --work sealed
```

CPU 运行时的版本由每臂 fit.json 记录。设备信息由 device.json 记录，完整批次日志见 run.log。结果包内保存的是 sealed 下的相对路径，恢复时放进上文 D。先行的负载诊断单独保存于 D/load_diagnostic。它在 M4 上使用相同 C 代码、单线程和低优先级，启动时系统一分钟平均负载 13.40，结束时 68.83。210.29 秒墙钟只获得 86.98 秒进程 CPU。第 6 次细网物理更新在 199.73 s 时接纳，第 7 次只完成一个频率的候选审核。随后停止该进程，未生成其余臂、留出读出或评分。正式比较在 Colab 从头重算所有臂，不应用该诊断的材料。
