# Fresnel 3D 连续界面反演

检验同一套 PP 拟合波支持的连续界面，能否同时恢复接近公称材料的几何、降低跨频和跨极化的真复波误差。适用对象分别为两个均匀介电球和一个带平端盖的均匀介电圆柱。两者允许不同材料、连续位姿和尺寸，自由度少于体素，也带有更强的拓扑先验。

## 原始观测与标定

Geffrin–Sabouroux 的 IOP 2009 三维实验，两件实物分别为 TwoSpheres（target-00）和 Cylinder（target-02）。拟合输入为官方处理视图中 4.00–7.25 GHz、排除 5.25 GHz 的 13 个 PP 频点，去掉作者标记的 PP 饱和行。预测键固定为 45,927 条，评分端按实际记录合并同频 TP、带内 PP、带内 TP、带外 PP、带外 TP 五组。每一组另保留逐频的复数误差。有限距离电场接收取赤道方向上的竖直分量，入射主合同比较归一化平面波，源极化沿文件角度。有限距离点源是固定材料的敏感性读出。 [物理与数据合同](../../port_maxwell_gpu_fresnel_20261207/refine/FREEZE_ZH.md) · [原实验论文](https://doi.org/10.1088/0266-5611/25/2/024001)

- **圆柱主对照。** 沿用历史 TwoSpheres 传递校准，标定物是另一件实物。未知高度臂从低频 PP 镜对称相位差获得初始 z 后，允许 z 及其他参数共同变化。固定高度臂在整个拟合过程固定 z=+36.75 mm。两臂共享 13 频匹配和全频材料。
- **双球原发布标定。** IOP 论文第 3.2 节使用独立的 70 mm 不锈钢球做逐频复标定，以原点幅度 1、相位 0 的平面入射确定量纲。同一复系数用于各极化、角度和实物。单位追加增益臂直接使用这一处理合同，不读取历史双球追加校准系数。官方散射波含发布者的目标内漂移预处理，适用范围是在给定发布数据视图下的频率和极化外推。 [原实验论文第 3 节](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/pdf#page=7)
- **双球历史追加标定。** 历史模型从已知尺寸、介电常数的 TwoSpheres 和该件实物的 PP、TP 复波回归单位以外的传递系数，且涵盖本轮预测频率。这一臂用于与沿用同标定的体素历史记录对照，属于同物体已参与仪器转移估计的结果。 [历史标定合同](../../port_maxwell_gpu_fresnel_20261207/refine/TWOSPHERES_ZH.md)
- **原始空场敏感性。** 发布档的空场列属于原始量纲。将 TwoCubes 和 CubeSpheres 档中的空场入射列单独取出，比较近前向赤道 PP 与以原点单位横向电场归一的点偶极并矢，回归原始视图传递系数。以等 PP/TP 增益作假设，用理论 TP 零通道估计 PP 泄漏，另报平面空场、角窗、换角和换空场批次的差。作者曾发现空场标定在本 3D 配置表现欠佳，故该结果只作原始视图敏感性，适配的目标标签为 `raw_difference`。 [原实验论文第 3 节](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/pdf#page=7)

## 连续前向

双球分别拟合两个半径、两个介电常数、两球中点、连线方向和非负间隙。球内外使用完整电磁多极基。球面的连续 E/H 切向条件给出各球 T 矩阵，两球之间用出射向正则波的平移算子耦合，计算 ⁠`(I−TW)⁻¹T a`。保存代数状态残差、拟合阶数及同候选高阶 7→10 的复波变化。两个球可相切，接触附近场的收敛看阶数审计。 [Treams 原理及软件](https://arxiv.org/abs/2309.03182)

圆柱拟合中心、轴方向、半径、半长和实介电常数。几何是圆柱壁和两个平面圆盘，其交线为锐边。采用边界配置法，在介质内域的虚拟源表示域外出射场，在介质外域的虚拟源表示域内无源场。每个虚拟源保留两个切向电偶极矩和两个切向磁偶极矩。令 (G_q=(I+q^{-2}\nabla\nabla)e^{iqr}/(4\pi r))、(C_q=q^{-1}\nabla\times G_q)、(q=k\sqrt{\epsilon_r})。电、磁两个场族为 ((G_q,-i\sqrt{\epsilon_r}C_q)) 和 ((iC_q,\sqrt{\epsilon_r}G_q))，其中磁场以自由空间波阻抗归一。每个侧壁、端盖采样都同步匹配两个 E 和两个 H 切向分量。按各面的物理面积加权，在列归一后的正规方程加 (10^{-8}I) 求最小二乘的场系数。三档尺寸依次为 432×336、896×784、1440×1168。独立边界节点避开锐边本身，并保留靠近锐边的加密节点，公布 E/H 跳量和两两复波变化。边界含真实锐边不保证等效点源在锐边附近已经收敛，物理判读要和这些审计并列。

拟合先用两个被许可的低频搜索尺度与方向，随后同一候选必须完成全部 13 频 PP 损失。墙钟含各阶段候选、数值差分以及 T4 与 CPU 之间昂贵的同步开销，留出形状固定后的加阶复算及独立节点审计单列。标称尺寸和介电常数仅存在于离线评分代码。横切面、矢状面与冠状面对照使用统一色标，名义体积和误差通过连续区域积分估算。实测缺少单独的重复测量噪声标准，因此不给这两件实物套用合成题的 σ 门。

## 复现

在项目根目录生成在线包。打包阶段只抽取合法 PP 波形、预测键和仪器元数据。

```bash
local_code=research/paper2_unified_benchmark_20261208/fresnel_interface
bundle=.artifacts/paper2_unified_benchmark_20261208/fresnel_interface_online.zip
uv run --with numpy python "$local_code/build_payload.py" --out "$bundle"
```

解包到 Colab T4 的专用目录。圆柱前向用 CuPy FP64，双球用 Treams 和 SciPy 在同一 Colab 会话中解小型复系统。每个分支单独启动方便恢复。

```bash
python -m pip install treams
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -u run.py --online data/iop_processed --out interface --budget 210 --case spheres_unit
python -u run.py --online data/iop_processed --out interface --budget 210 --case cylinder_free
python -u run.py --online data/iop_processed --out interface --budget 210 --case cylinder_fixed
```

回收每臂 `SEALED.json`、各精度数组和原顺序预测到评分端。评分器先验收所有指定臂再访问留出文件。

```bash
python "$local_code/score.py" --sealed /path/to/results --online /path/to/data/iop_processed \
  --vault .artifacts/port_maxwell_gpu_fresnel_20261207/scorer_raw --out /path/to/scored \
  --case spheres_unit cylinder_free cylinder_fixed
```

## 圆柱周向对称加密复算

圆柱侧壁和端盖都按局部轴线均匀划分周向角度，源环和配置环用相同角数 \(N\)、不同周向初相位。局部切向基随角度一同旋转，因此边界矩阵满足 \(A_{\ell m}=K[(m-\ell)\bmod N]\)。对角标做 FFT 后，每个角模态独立求解，矩阵为 \(N\,\mathrm{IFFT}(K)\)。原权重与原矩阵列归一化由 Parseval 等式保留，求解后逆 FFT 得到两域的全圆周系数，继续用实际有限距离接收位置读出。三档 \(N=20,32,48\)，单模态系统依次为 96×88、152×144、232×224。圆盘源环覆盖内部径向位置并省略孤立的圆心点源。物理圆盘没有中心空孔。

对照先验、13 频输入和 210 秒拟合预算与稠密圆柱臂相同。加密动机来自低分辨率拟合波，作为单独的加密复算登记。对原配置面逐块直接组装矩阵，检查 FFT 还原后的矩阵作用，再独立计算增密错位边界的 E、H 跳量。合成循环矩阵的直接与 FFT 作用相对差为 \(4.84\times10^{-16}\)，同列归一的正则化解相对差为 \(4.51\times10^{-15}\)。真实 Fresnel 的精度与成本另看 T4 回执。

周向加密的在线求解入口为 `surface_cyclic.py`。用单独目录保存每个分支的参数及封存结果。

```bash
python -u run.py --online data/iop_processed --out interface_cyclic --budget 210 \
  --case cylinder_fixed --cylinder-backend cyclic
python -u run.py --online data/iop_processed --out interface_cyclic --budget 210 \
  --case cylinder_free --cylinder-backend cyclic
```

## 复杂实物的双球拓扑约束

用同一个双球多极拟合器解释 TwoCubes 和 CubeSpheres，各自直接复用历史共同合同的官方 PP 输入与预测键。两个档案的拟合行数分别为 28,107 和 28,081，预测都请求 45,927 条。追加传递校准来自另一件实物 TwoSpheres，双球的尺寸、材料、位姿与间隙全部照原参数搜索范围拟合。测试针对固定双球拓扑对真实复杂靶的适用性。允许任意连续界面拓扑的算法另需自己的检验。

独立在线包与调用如下。评分时指定同一包的解压目录和最终封存目录，由离线评分器读取 TwoCubes 与 CubeSpheres 参考及留出数据。

```bash
uv run --with numpy python "$local_code/build_payload.py" --challenge-only --out /path/to/challenge.zip
python -u run.py --online data/iop_processed --out interface_challenge --budget 210 --case challenge
python "$local_code/score.py" --sealed /path/to/returned/interface_challenge \
  --online /path/to/extracted/data/iop_processed --vault /path/to/scorer_raw \
  --out /path/to/scored --case two_cubes_two_spheres cube_spheres_two_spheres
```
