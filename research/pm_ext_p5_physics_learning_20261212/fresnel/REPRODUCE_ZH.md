# Fresnel 三维实测的计算与复现

[冻结方案](FREEZE_ZH.md) · [合计](summary.csv) · [原波与分频](waves.csv) · [体积与切面](material.csv) · [同机时钟](costs.csv) · [逐步验收](accepted.csv) · [物理复验](verification.csv)

## 先验与场方程的边界

取时谐约定 \(e^{-i\omega t}\)，共用一个频率不变的实对比度 \(x=\varepsilon_r-1\)。母离散量以三分量体电流表示，\(C=\operatorname{diag}(x)\otimes I_3\)，\(G=G^T\) 为含立方自项和近单元积分的复对称并矢核。每个激励列满足

\[
 J=C(E^{\rm inc}+GJ),\qquad E=E^{\rm inc}+GJ .
\]

记 \(S=\{i:x_i>0\}\)。对 \(i\notin S\)，\(C_i=0\) 立即给出 \(J_i=0\)，对于 \(i\in S\) 则有

\[
 (I-C_S G_{SS})J_S=C_S E^{\rm inc}_S,\qquad
 E_W=E^{\rm inc}_W+G_{WS}J_S.
\]

第一式采用每频一次复双精度 LU，解 36 个虚拟接收源。在需要求导的已接纳点复用同一分解，求出 81 个发射源的响应。第二式只须计算待更新坐标集 \(W\) 的畸变场，包括拟新增的空气格。离散模型中这两式对给定材料精确成立。**压缩假设发生在材料更新时**，最多保留 512 个非零格，约占全盒 3.70%。限制支撑有助于控制计算量，也可能误删弱结构。代码没有预置物体位置或体积。

设 \(U,V\) 分别为发射与虚拟接收的入射模态矩阵，\(a\) 包含接收尺度与单元体积。原波 \(Z=a V^T J_U\)。因为

\[
 (I-CG)^{-1}C=C(I-GC)^{-1}
 =\big[(I-CG)^{-1}C\big]^T,
\]

同一原波可写成 \(a J_V^T U\)。对 \((I-CG)J_U=CU\) 微分得 \((I-CG)dJ_U=dC(U+GJ_U)=dC E_U\)。又 \(E_V=(I-GC)^{-1}V\)，所以

\[
 dZ=a V^T(I-CG)^{-1}dC E_U = a E_V^T dC E_U .
\]

以上 \(T\) 指转置，不共轭。只取真实测量键。若 \(p=g\overline{Z}\) 为冻结 PP 仪器映射，\(r\) 为测量空间复向量，则 \(\operatorname{Re}\langle r,g\overline{dZ}\rangle=\operatorname{Re}\langle g\overline r,dZ\rangle\)，这里内积为 \(u^H v\)。因此实材料梯度用物理 Jacobian 的 Hermitian 转置作用到 \(g\overline r\) 后取实部。TP 读出由同键的物理 PP 乘冻结泄漏系数，加到定标 TP。未测的角度没有补零约束。

每个受测候选在全部 13 个拟合频率检查未移位方程逐模态相对残差，超时不能接纳。公式在空气格的残差严格为零，因此支撑内范数等于全域范数。[verify.py](verify.py) 另将 7.50 GHz 的电流放回全域，用旧版 FFT 算子重算原方程，对照全部 PP、TP 预测，并在独立随机稀疏材料上核对进入空气格的中心差分、共轭实伴随和双边扩散的守恒。后三项只检验算子，未读实物真值。

## 重跑和独立评分

在项目根目录执行。数值包的默认位置为 `.artifacts/pm_ext_p5_physics_learning_20261212/fresnel/`。标准件增益取已冻结的 [TwoSpheres 官方处理标定](../../port_maxwell_gpu_fresnel_20261207/refine/evidence/twospheres_iop_processed.json)。可由[原标定代码](../../port_maxwell_gpu_fresnel_20261207/refine/twospheres_calibrate.py)使用独立标准件重建。测量和来源见 [IOP 2009 数据页](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/data) 和[母审计](../../port_maxwell_full_audit_remediation_20261211/D_FRESNEL_ZH.md)。原始文件由发布者提供，结果包仅保存预测与其几何键。

```bash
P=research/pm_ext_p5_physics_learning_20261212/fresnel
OLD=research/port_maxwell_gpu_fresnel_20261207
CASE=.artifacts/pm_ext_p5_physics_learning_20261212/fresnel_from_iop
PY=Gaussian/.venv_nn/bin/python
mkdir -p "$CASE"
"$PY" -B "$OLD/fresnel_split.py" --fetch --raw "$CASE/raw" --audit "$CASE/split.json" \
  --online "$CASE/online" --vault "$CASE/scorer" --observation iop_processed
cp "$OLD/refine/evidence/twospheres_iop_processed.json" "$CASE/online/calibration.json"
"$PY" -B "$P/run.py" --online "$CASE/online" --work "$CASE/sealed"
"$PY" -B "$P/score.py" --work "$CASE/sealed" --vault "$CASE" --out "$CASE/report"
"$PY" -B "$P/verify.py" --work "$CASE/sealed" --online "$CASE/online" --out "$CASE/report"
"$PY" -B "$P/diagnostics.py" --report "$CASE/report"
```

若出版方页面不能自动取件，先将八个原始 `.exp` 放入 `$CASE/raw` 后省略 `--fetch`。普通 Python 环境装 NumPy、SciPy 即可在前三个脚本中使用。已存母观测可直接以以下命令操作，新的反演请指定一个空的 `--work`，已有封存会自动跳过。仅复评分本轮材料时省略第一条。以下沿用上面的 P 和 PY 变量。

```bash
"$PY" -B "$P/run.py"
"$PY" -B "$P/score.py"
"$PY" -B "$P/verify.py"
"$PY" -B "$P/diagnostics.py"
```

[run.py](run.py) 在线只打开目标拟合波、预测几何和冻结定标。保存每一步的材料和拟合预测 `stepNN.npz`、最终 `fit.npz`、逐步时钟与解算计数 `fit.json`，然后重解所有 45,927 个指定读出键，保存各终点的 `heldNN.npz`、`sealed.json` 及总清单 `all_sealed.json`。[score.py](score.py) 检查四个终点后，按 MHz、发射方位、发射极角、接收方位和极化五列物理键与实测合并。PP 饱和行只在评分时按原标记剔除。相对误差按复数能量合并，额外列出复 RMS，均无增益再拟合。

`primary` 为每臂 210 秒内独立接纳的最后一点。`common` 为该物两臂共同达到的最大接纳步数，步数相同时与主表相同。两种读法以及分频均是配对条件。CPU 时间与墙钟可能明显不同，实际接纳步数会随系统负载变化。训练耗时为零，去噪是固定算术操作，物理方向与全波审计单列。拟合墙钟包含建模、物理求解、推断、记录和超时操作。总批次墙钟另含启动、并行调度、最终写盘、公开设计读出及其封存。历史标准件仪器校准成本由原研究共享，不计入单目标时钟。

`maps.npz` 中两个实物各有 `_gt`、`_B`、`_DBIM` 和公共步数的 `_B_common`、`_DBIM_common`。这些都是按 x、y、z 排列的实对比度。这里的 gt 表示发表资料推算出的名义体积分数乘名义材料对比度，仪器未测逐格介电常数。`_idx` 和 `_mm` 给对应三个切面的位置。体积的单位为 mm³，切面面积为 mm²。
