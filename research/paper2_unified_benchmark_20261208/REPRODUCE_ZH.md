# 复算 Paper 2 的三张表和四幅图

本轮真实测量继承两篇 Fresnel 论文的观察坐标、原始波列和饱和条目。合成壳保留全部训练、留出、拟合候选和重解波。每个对象的两套预算都是同一母体的配对条件。数据字典在 [冻结合同](FREEZE_ZH.md)。Fresnel 原测量从官方来源取得，由原项目解析脚本生成同一掩码。 [实验组原始发布](https://doi.org/10.1088/0266-5611/25/2/024001) · [既有文件解析](../port_maxwell_gpu_fresnel_20261207/fresnel_split.py)

## 设备与目录

使用已授权的 Colab Tesla T4 运行 `voxel/`、`fresnel_interface/`、`atlas/t4_*.py` 与高阶参考。运行时包括 Python、NumPy、SciPy、`threadpoolctl`、CUDA 匹配的 CuPy 和 `treams`。按阶段单卡独占。Mac 只运行低维共享迹，最多两个 1 线程 BLAS 工作者。公开包不需要用户的 Colab 会话或传输凭据。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
p2=research/paper2_unified_benchmark_20261208
work=.artifacts/paper2_unified_benchmark_20261208
```

## 三维薄壳

原参考生成在与反演分离的目录运行。生成入口将材料种子和高阶波保存在评分库，只把 `online/` 与 `query/` 交给候选生成。公开归档中的已实现噪声和两档复波可直接复用，免去重新生成。四个母体的最大参考差分别是 0.03642、0.09114、0.03027 和 0.02381σ。

```bash
# 在分离的 Colab 参考目录，加载生成包后执行
python -u "$p2/shell/issue_reference.py" acquire-colab --jobs 2

# Mac，小维共享迹；目录结构按公开包
python -u "$p2/shell/run_local.py" --jobs 2

# Colab，在在线包解压根目录执行；每个阶段单独等终态
python -u voxel/campaign.py shell
python -u voxel/campaign.py shell_historical
python -u voxel/campaign.py shell_extended

# 回到评分机，审计所有训练和预测终态，再解封评分
python -u "$p2/shell/score_sealed.py" --jobs 2 \
  --gpu-root "$work/colab/paper2_unified/shell_extended" \
  --gpu-root "$work/colab/paper2_unified/shell_fits"
python "$p2/shell/render_shell.py" --main-figure "$p2/figures/figure3_blind_shell" \
  --all-cuts "$p2/figures/shell_sections"
```

`readout` 的独立笛卡尔偶极复解只取已经封存的材料与留出几何。参考端和候选端共用功率波单位，布局、离散退化及时间由脚本登记。它提供卷积或迹层误差的诊断，主盲分采用首次注册的各臂预测。 [候选物理解耦](shell/RANK_AND_READOUT_ZH.md)

评分目录 `waves/` 每件实物写一个 CSV。`use` 指明拟合或留出，`block` 对应采集组；发射和接收模式从 1 起编。每行保留实测与预测复波的实部和虚部，同时保留合成数据的清洁参考。`error_over_noise_rms` 为该通道的复差幅度除以噪声均方根。同一留出块内对该列做均方根，得到表 3 对应的一件材料波误差。`cuts/` 包含每个真材及重建截面的完整数值，三个坐标面与图使用同一顺序。

## Fresnel 实测与体素

公开档案给出全部可用的预测键和冻结仪器条件。加入同一官方 PP 输入后，先生成五组预测并落盘。`run.py` 对连续双球和连续圆柱直接优化实参数，`voxel/fresnel.py` 读取同一原复波、掩码、极化和位置。所有重解在 Colab。历史 TwoSpheres 追加定标允许比较同条件法，官方的独立金属球标定作为同靶主轴。

从官方来源恢复原始档的入口如下。给重制的拟合包和评分库使用新的输出目录。`--audit` 写来源和合法掩码的统计。实测预测数组中的 `keys` 与请求文件逐行对应，`waveform` 保存同样顺序的完整复数波。已封存数组与官方实测波可直接用于复算精度。

```bash
prior=.artifacts/port_maxwell_gpu_fresnel_20261207
rebuild="$work/fresnel_resplit"
python research/port_maxwell_gpu_fresnel_20261207/fresnel_split.py \
  --raw "$prior/raw" --fetch --audit "$rebuild/audit.json" \
  --online "$rebuild/online" --vault "$rebuild/scorer_raw" \
  --observation iop_processed
```

```bash
# Colab 在线包根目录
python -u voxel/campaign.py fresnel
python -u voxel/campaign.py fresnel_original_schedule
export PYTHONPATH=refine:voxel
python -u voxel/fresnel_fixed_material.py --case spheres
python -u voxel/fresnel_fixed_material.py --case cylinder_centered
python -u voxel/fresnel_fixed_material.py --case cylinder_aligned
```

连续界面的各阶段用 [运行说明](fresnel_interface/README_ZH.md) 的三个在线包。务必保留 `SEALED.json`、拟合材料和完整复波请求数组。后处理可重建各条目的绝对 RMS、相对 L2、材料体积 IoU 和三正交切面。

周向圆柱封存后，数值诊断复用固定高度候选，在 4.00、7.50、7.75 和 8.00 GHz 请求上把每个 Fourier 模式的壁面及端盖匹配环加倍。它的接收键和材料来自原封存，保存新旧配点波差、两级边界细化差和独立边界跳量。 [配点复核源码](fresnel_interface/boundary_resolution.py)

```bash
# Colab, in the cyclic cylinder packet with the sealed candidates present
python -u boundary_resolution.py --case cylinder_fixed
```

```bash
colab="$work/colab"
online="$work/fresnel_online/data/iop_processed"
vault=.artifacts/port_maxwell_gpu_fresnel_20261207/scorer_raw
python "$p2/fresnel_interface/score.py" --online "$online" --vault "$vault" \
  --sealed "$colab/paper2_interface_challenge/interface_challenge" \
  --out "$work/offline_challenge" --case two_cubes_two_spheres cube_spheres_two_spheres
python "$p2/fresnel_score_all.py" --online "$online" --vault "$vault" \
  --cyclic "$colab/paper2_interface_cyclic/interface_cyclic" \
  --fixed "$colab/paper2_unified/fresnel_fixed_material" \
  --challenge "$work/offline_challenge/scorecard.json"
python "$p2/figure_fresnel.py"
```

## 算子与文章文件

从旧 99 行及原附面板直接读账本。新增标量移位复用完全相同的原核、源数预算和双精度残差门。旧／新支撑代理对 (D/\lambda_0=2.5) 有耗壳的迁移使用四臂同机配对。

```bash
# Colab，在已有共同 FFT 文件加入实验代码后执行
PYTHONPATH=refine python -u t4_shift.py scalar_shift
PYTHONPATH=refine python -u t4_support_large.py support_large

# 评分机，在新 T4 收据回传到 atlas/new_t4 后制图
python "$p2/atlas/build.py"
python "$p2/figure_mechanism.py"
python "$p2/paper_tables.py" --shell "$work/shell/score/results.json"
```

LaTeX 表使用 `booktabs` 与 `graphicx`。逐物体 CSV/JSON 和复波档案在同一发布页。学习阶段为零，在线拟合、独立参考生成、冻结材料重解和评分绘图分开计账。

成稿图采用《构建 IEEE 配图流水线》的 7.16 英寸双栏画板、共享样式、固定色标和实际渲染布局检查。图内使用英文与论文方法原名。PDF 嵌入字体，PNG 原尺寸 600 DPI。图 1 和图 4 可从已有公开账本单独重绘。图 2 和图 3 读取评分阶段保存的波误差与切面数组。 [英文图注和数据入口](FIGURE_CAPTIONS.md)

```bash
python "$p2/render_figures.py" --figures 1 4
python "$p2/render_figures.py"
```
