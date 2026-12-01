# 同一 Soft-CIE 总电流仿射空间对照

主确认的 R2 使用 $J=J_b+T_{\mathrm{air}}a$。这里改用 $J=J_d+T_{\mathrm{air}}a$，其定义域逐层等于同端口掩码下 Soft-CIE 的总电流仿射空间，$T_{\mathrm{air}}$ 仍由同一原生投影 IDFT 和显式可见 DPCS 构成。尽管 $J_d$ 可并入可见方向，$J_b$ 的暗电流仍可能落在当前傅里叶空间之外。对照从同一物理石胚及原频背景场起步，每臂随后按原有规则独立刷新，令 $w=J-J_b$，用准确的偏置 $J_d-J_b$ 表示 $w$。实数带符号行权重、原损失、物理候选审计和起始石胚选择不变。

每次新背景首先把 $J_b$ 最小二乘投影到合法总电流空间得到暖电流。只在同一背景升阶时运输既有 Fourier 和可见系数，保留物理场及材料中间状态。计算用原生投影傅里叶 Gram 的低秩修正，数值检查则另外显式生成原生 IDFT 基域，逐源独立解最小二乘。两件非空气入选石胚的独立投影相对误差最大为 $5.64\times10^{-13}$，二者的 $J_b$ 初始暗电流越界相对量为 3.14% 和 9.17%。随机系数的仿射抽样、暖电流正规方程和嵌套坐标运输均通过 $10^{-11}$ 检验。 [复现检查](verification/common_origin_comparison.json)

|开发观测|同一初始石胚|主 R2 Φ / 更新|严格共同仿射空间 Φ / 更新|
|---|---|---:|---:|
|va1_dev_000__full10|包络|.040436 / 108|.041532 / 108|
|va1_dev_001__half10|空气|.144605 / 108|.141784 / 108|
|va1_dev_002__full10|高斯|.377433 / 108|.400853 / 40|
|va1_dev_003__half10|空气|.164107 / 108|.151608 / 108|

四件起始石胚逐元素相同。002 的严格共同空间第一次刷新后，暖电流相对偏差为 63.48%，后两层都在实际第二步达到 E01 系数变化门。E01 只测相对系数变化，落在物理暖电流空间外的程度由单独诊断衡量。严格共同空间在两个全环配对上的原目标变差，在两个半环配对上改善。三件双方都完成 108 次更新，002 的已运行步数不同，故四件整体比较为按墙钟和真实阶段停机的路径对照。这些开发证据给出了主 R2 仿射原点的实际影响，材料优劣由后续离线评分判定。 [全部封存回执](runs/common_origin/RUN_RECEIPT.json)

实际对照墙钟 34.17 秒，工作进程 CPU 13.78 秒，8 次运行均封存。独立坐标核验另计墙钟 0.53 秒。未读取材料真值。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  ../../../Gaussian/.venv_nn/bin/python run_track.py development r2 runs/common_origin_replay \
    --workers 1 --wall 12 18 35 --updates 36 --audit-stride 12 \
    --arms carve carve_common_origin \
    --ids va1_dev_000__full10 va1_dev_001__half10 va1_dev_002__full10 va1_dev_003__half10
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  ../../../Gaussian/.venv_nn/bin/python verify_common_origin.py \
    --run runs/common_origin_replay --out runs/common_origin_replay/verification_comparison.json
```
