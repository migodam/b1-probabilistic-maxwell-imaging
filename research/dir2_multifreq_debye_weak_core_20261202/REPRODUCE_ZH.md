# DIR2 复现入口

[主报告](REPORT_DIR2_ZH.md) · [冻结方案](FROZEN_PROTOCOL_ZH.md) · [理论](THEORY_DEBYE_WEAK_CORE_ZH.md) · [九点算子](NINE_POINT_OPERATOR_ZH.md) · [公开复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/dir2-multifreq-debye-20261202)

包内的 `blind/public` 是原始在线输入，`blind/reference` 是预测已封存后才离线使用的材料、洁净复场和留出真场，`blind/predictions` 是原始预算内预测。先复用这些数组，便能重建配对统计与共同色标图。观看或运行重新盲测时，将参考路径留给评分程序。

## 运行环境

本轮使用 macOS Apple Silicon 上的 CPython 3.13、NumPy 2.5.3、SciPy 1.18.1 与 Matplotlib 3.11.1，过程实际只用 CPU。所有 worker 将 BLAS 线程环境置 1。预测捕获用连续墙钟读取器，重跑时系统负载会改变截止前迭代步数。用于复核发表数字的入口是原始 `SEALED.json` 和保存预测。

在解包目录运行，`python` 指向有上述依赖的环境。Mac 的 `sandbox-exec` 提供在线数据路径隔离。其他平台可直接读包评分，只有建立了等效数据隔离后才可把本地重新训练称为盲测。

```bash
export PYTHONPATH="$PWD/code:$PWD"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

python -B code/score.py blind blind/public blind/reference blind/predictions \
    FROZEN_THRESHOLDS.json reproduced_scores --workers 4
python -B code/figures.py blind/reference blind/predictions reproduced_scores \
    development/DEV_PHYSICS.json reproduced_figures
```

图集改由三个绘图进程分批完成，原流水在已经完整写出评分与代表图后退出绘图阶段。其余页由 atlas_resume.log 记录。原预测、离线重解和全部统计保持同一封存版本。

封存中的输出时间与阈值存档的复制时间在某些解包器中变化。复核时使用保留修改时间的标准 `tar -xf`。评分入口要求所有预测只读，也要求阈值冻结期早于原盲运行。归档原始预测不可写且其 `SEALED.json`、阈值与完整耗时都保留原始时间。

## 原采集与新的盲流程

- `code/generate.py` 只在获取角色运行。选一个全新目录，`--mode blind` 调用系统随机数。发布的私有 `acquisition_receipt.json` 含原 seed，供重新生成同样物理数据时用 `--replay-seed`。
- `code/run_online.py` 为四个进程配置系统文件访问拒绝与无网络。所有被封存私有输入的路径只用于系统拒绝探针，与复场无关。在线的数值入口为 `code/invert.py`。
- `code/run_offline.py` 启动有参考读取权限且对在线输入和预测禁止写入的评分进程。所有评分函数先读封存标志并检查期次，再读真实核和留出复场。
- 当前 DEV 阈值可由 `python -B code/score.py calibrate development/predictions development/reference recalibrated_dev.json --hop-supplement development/hop_corrected` 从原保存 DEV 预测复算。正式完整流水线为 `run_blind.sh`，运行前给 `DIR2_PYTHON` 设环境绝对路径并在没有旧盲目录的副本运行。
- 今日开发集采集是在最终物性真图公式落实前生成。DEV 与盲集共用接收、噪声、地图范围、弱核读出和反演。只有壁内扰动对匹配液小极点幅的细微权重不同。预先暴露的 DEV 复场、阈值、稠密谱诊断与盲集各有单独路径。

压力件的纯弛豫和匹配液干预各固定其他材料量。

```bash
python -B code/dev_bath_control.py reproduced_bath.json
python -B code/dev_tau_control.py reproduced_tau.json
python -B code/dev_physics.py development/public development/reference reproduced_wide.json --wide --bounded --sphere
```

## 九点重放

```bash
python -B nine_point_small_audit.py --output reproduced_nine_point_small.json
python -B nine_point_audit.py --inherited-only --repeats 3 --output reproduced_inherited.json
python -B nine_point_audit.py --repeats 3 --output reproduced_compact.json
python -B nine_point_audit.py --full-tangent-only --grids 64 128 --output reproduced_tangents.json
```

完整紧致九点 128² 材料网格对应更大的实际 PML 求解矩阵。继承轴向九点的测试数字按其实际 64²/128² 方格。二者分开读取。第三条命令可能需要更长墙钟，保存的已执行原始计时位于复现包。Astra 的单位、条件奇异值与已知位置统计判据见 [理论](THEORY_DEBYE_WEAK_CORE_ZH.md)。

## 结果映射

无核数据没有真核谱能量作为相对 L2 的分母。发布表把 144 条阴性视图×方法的这一个字段置 NaN。候选、绝对弱区误差、检出和全部盲判结果均来自原评分。

| 文件 | 用途 |
| --- | --- |
| `blind_scores/signed_scores.csv` | 逐对象、孔径、噪声、方法的全部分数、分区误差、独立端口及实耗 |
| `blind_scores/summary.json` | 四视图平均、各视图与全部预定配对差的宿主自助区间 |
| `blind_scores/spatial_and_material_model_oracles.json` | 离线真值辅助的材料空间与纯相谱失配界参考 |
| `blind_scores/held_predictions.npz` | 双留出与两个交叉留出的原频预测 |
| `blind_scores/OFFLINE_RECEIPT.json` | 离线读取在预测封存之后、条数、实际正演残差 |
| `development/DEV_PHYSICS.json` | 同状态的单频/多频干扰子空间、五频网格迁移和删核 |
| `development/DEV_WIDE_PHYSICAL_SPHERE.json` | 宽壳共同坐标、有限谱 RMS 区域与白化残差信号上下界 |
| `FROZEN_THRESHOLDS.json` | 每臂×孔径×噪声的 DEV 阴性校准记录 |

独立 Sol 复核入口与独立输出见 [核验](INDEPENDENT_SOL_RECEIPT_ZH.md) 及 [独立代码](independent_sol/verify.py)。
