# 第三线便携复现依赖

2026-12-01 18:08 SGT 通过现有仓库的远端引用确认，当时 `main` 为 `907444047e126b5c2dec790c9f522753d36fee0e`。三个已发布研究目录的源码可按下表固定。对照和大网格实际导入的核心文件已用 Git 对象 ID 对过本地副本。Part 2 正式相关作业仍运行，当时远端没有 `va-cie-part2-20261201` 引用。 [现有项目仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging)

|上游|固定提交及仓库路径|第三线最小源码|
|---|---|---|
|TAP campaign|`4c644e1bcd9ac57dfb858413c1cb9a07eb773556`，`research/hc_cie_tap_campaign_20261130/`|`campaign_inputs.py`、`gpu_solver.py`、`physics_avl_cie.py`、`repair_physics.py`、`cuda_loop.py`|
|Track A|`90ac55b073a2f76c9bef0ad70d63a0ddc6712da5`，`research/hc_cie_large_scale_20261130/track_A/`|`large_data.py`、`large_helmholtz.py`。第三线 CPU 使用 SciPy 稀疏 Helmholtz9 预条件及原频 FFT|
|VA-CIE Part 1|`907444047e126b5c2dec790c9f522753d36fee0e`，`research/va_cie_tap_20261201/part1_current_space/`|`part1_io.py`、`engine/{__init__,shared,va_cie}.py`、`baselines/classical.py`。重生成新观测再带 `fine_fallback.py`|
|VA-CIE Part 2|当前本地 `.artifacts/va_cie_tap_20261201/part2_large_scale_engine/`。公开资产以实际 Release 为准|对照引用 `inverse_physics.py::gauss_newton_step` 的算法合同。运行由第三线 `controls_track3.py` 与 Track A 传播实现承接。第三线须取得同版 `dataset_multiband/online/`，留出复算另需 `dataset_multiband/offline/`|

运行时可维持以下相对布局。上游源码可从对应提交用 `git show COMMIT:research/…/FILE` 写入新的复算目录。网站发布目录可保留报告和便携入口。

```text
<实验根>/
  .artifacts/
    carve_isp_20261201/track3_flow_topological_carving/
    hc_cie_tap_campaign_20261130/
    hc_cie_large_scale_20261130/track_A/
    va_cie_tap_20261201/part1_current_space/
    va_cie_tap_20261201/part2_large_scale_engine/dataset_multiband/{online,offline}/
```

第三线在线运行以自己目录的 `inputs/public/{tap_stage1,tap_supplement,part1,large}` 与 `inputs/fresh20/online` 为入口。TAP 的 `campaign_evidence.zip` 仅保存两个在线目录的 manifest。便携复算另需观测和算子数组。完整 Inv_SLAM 可从原训练目录运行 `prepare_track3_online.py`。 [TAP campaign 复现](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_tap_campaign_20261130/reproduce.html)

- Part 1 的正式 `va_cie_part1_evidence.zip` 含 `inputs/primary/` 的训练数组和 `sealed/primary/` 的合成真值及留出复场。筛选用 005、006、015、016 四件。其 `inputs/archive/` 中六个 Austria、48 个 SRAP 阵列配对的训练文件与第三线所用字节一致。其同名 `r13_fresh_0021` 训练文件因 Part 1 网格变换有差异，第三线筛选用 TAP 保存的 24² 版本。144 个 R13/R14 的成对阵列观测从第三线准备的 TAP 公共输入取得。 [Part 1 公开发行](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/va-cie-part1-20261201)
- Track A 正式 Release 七卷保留其父采集和代码。Part 2 本地 `dispatch/input_full.zip` 含其带噪多频训练数据，`dataset_multiband/offline` 是独立评分源。第三线输入目录已准备指定 24 条的大尺寸在线文件。 [Track A 公开发行](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/hc-cie-track-a-20261130)
- Fresnel 沿用 Part 1 的原件复建。读者从 Fresnel 或 IOP 各自取得原 `.exp`，运行 Part 1 `python -B -m fresnel_restore …`，再将本轮 16 条 balanced 观测并入第三线 `inputs/public/tap_supplement`。离线选择采用独立源／收和互易去重边 ID。Part 1 恢复已验证其自身格式。第三线独立评分目前读取 Track 4 的 `offline_local` 格式，复用 Part 1 恢复包时需要显式映射同一批掩码和端口。 [Fresnel 来源与复建命令](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/va_cie_tap_20261201/part1_current_space/fresnel_inputs.html)
- 历史 96 件的离线材料依赖 TAP `load_truth` 指向的 `research/delegated/max_struct_r1/{r13_worktree,r14_worktree}/…/sealed_truth/` 与 `research/srap_cie_array_study_20261121/data/truth/`。Austria 按 TOP 原观测 `.runs/public/` 的几何和条件解析生成。完整工作区的 `portable_references.py` 可把固定参考导入独立的 `inputs/reference_bundle/`。发布便携包后，`offline_track3.py` 会优先读取此目录。
- 新 20 件的复算使用冻结的训练与独立封存参考。重新运行生成器会抽样另外一组材料。在线和评分依赖分目录存放。

Python 3.13 环境所见 NumPy 2.5.3、SciPy 1.18.1、PyTorch 2.14.0。运行反演还用 `threadpoolctl`，绘图用 Matplotlib 3.11.1。Mac CPU 使用 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`，并在 worker 中设单线程。
