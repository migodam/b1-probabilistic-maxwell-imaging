# 留出复场与 Fresnel 原始观测复现

封存在线选出的材料后，离线代码用同一个实对比度重解原波数 Maxwell 状态方程，在未参与反演的真实端口上计算相对复场误差。状态解采用双精度。对每个源要求 $\|J_s-\chi G_0J_s-\chi B_s\|_2/\|\chi B_s\|_2\le5\times10^{-8}$，右端为零时使用绝对残差。每件材料的非零支撑只分解一次，将各留出分组的照明按原始源编号合并成多右端；每个分组保持原源序、原接收编号与布尔掩码。

- `heldout.score_measured(key, chi)` 复用 TAP 的归档加载器。2005 原六组的 `held_source_res` 为历史源留出，`held_source_primary` 排除反向边出现在训练中的通道，等于 `held_source_reciprocal_res`。配平的 2001 和 2005 组使用共同独立源掩码与共同独立收掩码，分别记录 `held_source_primary` 和 `held_receiver_res`。
- `heldout.score_generated(case, chi, sealed_npz_path)` 使用生成时记录的 8 个独立发射方向和 16 个独立接收角，对细网格全波清洁留出复场计算 `held_field_res`。保存的源和接收编号对应各自留出数组的零基轴，角度用弧度保存。所有训练噪声和孔径视图共用该物体的独立留出。
- 两接口均返回 `(metrics, arrays)`。派生数组包括计算预测、掩码、源与收编号及逐源状态残差。真实留出复场保存在离线归档中。`held_offline_wall_s` 包含本次离线读入、运算和形成派生数组，`held_exact_solve_wall_s` 为共享状态求解及验收，`held_<split>_offline_wall_s` 为各分组的预测和评分。分解次数、实际照明右端和 CPU 秒另有记录。空气材料直接给出零电流。

## 从原始暗室文件重建本轮确切端口

从 Fresnel 数据站或 IOP 原始附件取得七列 `.exp` 文件，保留原始文件名。原文件与生成的离线测量包由各复算者本地持有。 [Fresnel 数据站](https://www.fresnel.fr/3Ddatabase/) · [2001 原始附件](https://iopscience.iop.org/article/10.1088/0266-5611/17/6/301/data) · [2005 原始说明与附件](https://doi.org/10.1088/0266-5611/21/6/S09)

### 使用正式 Part 1 便携包

在解压后的 Part 1 目录运行。2001 目录应有 `dielTM_dec8f.exp`、`twodielTM_8f.exp`，2005 目录应有 `FoamTwinDielTM.exp`、`FoamDielIntTM.exp`、`FoamDielExtTM.exp`。需要 NumPy 与 SciPy，便携包已带重建所需的 R8 标定、Track 4 切分及 TOP 分组源码片段。

```bash
python -B -m fresnel_restore \
  --raw-2001 /data/fresnel/2001_iop_17_6_301 \
  --raw-2005 /data/fresnel/2005_iop_21_6_S09 \
  --bundle inputs/archive --offline fresnel_offline
export VA_PART1_FRESNEL_RESTORED="$PWD/fresnel_offline"
```

恢复命令将 22 个实测观测并入 `inputs/archive/manifest.json`，保留现有合成观测与算子，另生成 38 个含独立或原始掩码的离线留出分组。GPU 反演使用 `inputs/archive` 的训练行。封存后，使用同一环境变量调用 `score_part1.py` 或 `heldout.score_measured`。`fresnel_offline/manifest.json` 指向本次恢复的训练包，移动时应保持两者相对位置。虚拟五份七列文件已在无历史研究目录的临时便携包上重建和离线跑通全 22 条，连续执行两次的训练数组一致。 [便携重建代码](fresnel_restore/bundle.py) · [原 R8 数值片段](fresnel_restore/r8_acquisition.py) · [原 Track 4 掩码](fresnel_restore/track4_masks.py)

### 完整研究工作区的历史入口

从工作区根执行。项目内默认原件目录为 `research/delegated/a2_literature/data/`，其下按年代放入 `2001_iop_17_6_301/` 与 `2005_iop_21_6_S09/`。两个原件目录也可通过 `FRESNEL_2001_DIR`、`FRESNEL_2005_DIR` 指定。

2005 原六组沿用 2026-11-20 原准备程序。它从 `FoamTwinDielTM.exp`、`FoamDielIntTM.exp`、`FoamDielExtTM.exp` 计算同一 60²/0.20 m 离散、同一空场标定和各自训练源分组。按本轮原观测 ID 逐条执行。 `public/` 训练包和 `heldout/` 留出包生成于该程序旁的 `.runs/`。

```bash
for observation in FoamTwinDielTM_8GHz_13tx FoamTwinDielTM_8GHz_6tx \
  FoamDielIntTM_6GHz_6tx FoamDielIntTM_8GHz_6tx \
  FoamDielExtTM_6GHz_6tx FoamDielExtTM_8GHz_6tx; do
  python3 -B research/top_venue_killtest_20261120/run_killtest.py prepare --case "$observation"
done
```

2001 的两个 2 GHz 对象以及 2005 的三个 6/8 GHz 泡沫对象，沿用 Track 4 的等独立边数连续/交错两布局。历史程序生成 `public_local/`、`offline_local/` 和 `CASES_AND_MASKS.json`。其中 2001 使用 24²/0.16 m，2005 使用 60²/0.20 m。接收留出取共同训练源上的 245–305 度观测，源留出在两个布局均未用过的源上构造。上方的便携入口适用于当前复算。 [Track 4 冻结合同](../../hc_cie_tap_campaign_20261130/reference/fresnel_balanced/FREEZE.md) · [Track D2 布局与不同网格](../../hc_cie_large_scale_20261130/track_D/sub2_interleaved_hardware/fresnel/REPRODUCE_ZH.md)

```bash
python3 -B .artifacts/hc_cie_parallel_20261129/track4_array_wavefront/fresnel/prepare.py
```

本轮的在线归档继续使用 TAP `campaign_inputs.py` 导出的训练包。离线重评分直接使用上述 Fresnel 准备文件。训练接收掩码许多列不同，按原始源、收编号复算。公开派生包可在封存和评分之后由 `part1_io.save_npz(...)` 写出 `heldout` 返回的数组。
