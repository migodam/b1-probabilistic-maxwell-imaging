# Track 3 合成观测及复现入口

[冻结设计](SYNTHETIC_FREEZE.md)固定了对象选择、收发坐标、密度扩展和噪声配对。研究问题是同一跨网格数据合同下提高发射方位密度，是否会加强可利用的多源电流互易约束。每种几何固定 20 个接收，改变 10、18、24、36 个源。密度扩展按固定次序补放原阵内的源，10 条原源保持原顺序。代码的具体实现对初始九段位逆序，然后按广度优先、同一父区间先左后右枚举二级子区间。冻结文字中同层的位逆序指父区间的顺序，精确坐标见病例元数据。全部方法共享同一观测数组。四种几何的矩阵对应不同源类型或空间角窗，几何间差异是整套阵列的联合效应。

Austria 用 R8 项目对 2016 NIE 文献形状的独立生成实现，三种 εr 同形状、正常朝向。SRAP 用原主队列中每族编号最小的既有材料对象，沿用原作者的实现和种子。独立形状共七件，三个 Austria 对比度一并按配对条件计。六个 SRAP 明确为曝光对象。新 εr、密度和偏置观测是已有形状上的新增观测。本设计检验机制和稳定性，不充当盲形状泛化验证。

## 物理算子

二维标量 TM，Hankel 第一类外传约定，频率 400 MHz，自由空间波速 3×10⁸ m/s，ROI 为中心在原点的 2 m 方域。行按 y 递增，列按 x 递增，C-order 展平。令 \(h=2/N\) 为像元边长，\(a=h/\sqrt\pi\) 为等面积圆盘半径，\(k=2\pi f/c\)。均匀离散 Green 核与接收核分别为

\[
 G_{ij} = \frac{i\pi}{2}ka J_1(ka)H_0^{(1)}(k\lVert r_i-r_j\rVert)
 \quad(i\ne j),\qquad
 G_{ii} = \frac{i\pi}{2}ka H_1^{(1)}(ka)-1,
\]

\[
 S_{\ell i} = \frac{i\pi}{2}ka J_1(ka)H_0^{(1)}(k\lVert p_{\ell}-r_i\rVert).
\]

\(J=\chi\odot(E+GJ)\)，\(Y=SJ\)，\(\chi=\epsilon_r-1\)。Green 作用沿用旧 EqualAreaGreen 的双轴 Toeplitz FFT，把真实滞后嵌入尺寸至少 \(2N-1\) 的卷积域，逆 FFT 后截回 \(N\times N\)。接收核已含圆盘积分系数，无额外像元面积乘数。平面波 \(E=e^{ikd\cdot r}\)，线源 \(E=(i/4)H_0^{(1)}(k|r-t|)\) 经原 128² 无目标校准及该源数共同幅度缩放。\(E\) 的面积平均平方和在无目标参考网精确对齐到 10，对应 2 m 方域积分 40。粗细网均实测该值以揭示空间求积偏差。

数据生成用细网 \(\chi\) 活跃单元上的 Jacobi 预条件 GMRES。正演同一物体的不同 Rx 和源数可复用完全相同的单位源解，输出按相应源增益线性重标定。32² 求解使用同一算子合同，位移比例、积分半径和接收矩阵按粗网重算。空间变化的 SRAP 材料的公开元数据中使用 `eps: null`。材料和数据来源详见[实验手册](../../../research/experiment_handbook/README.md)、[SRAP 冻结合同](../../../research/srap_cie_array_study_20261121/DATA2D_DESIGN_ZH.md)及[原二维算子](../../../research/delegated/max_struct_r1/r8_worktree/research/research_max_struct_r8/src/paper_physics.py)。

## 目录及取值

| 路径 | 内容 |
|---|---|
| `data/synthetic/train/<case>.npz` | `E[1024,s]`、`S[20,1024]`、`Y[20,s]`、`mask[20,s]`、复标量 `kdx=k*h`、`shape=[32,32]`、JSON `meta`。`meta` 为合法采集信息和既定条件标签，与材料值无关的算法应只读取矩阵、波数、形状及掩码。 |
| `data/synthetic/eval/<case>.npz` | 离线使用。干净训练场 `train_clean`、32² 面积平均对比度 `truth`、留出阵列的 `E[1024,8],S[16,1024],Y[16,8],mask[16,8]`，及 `Y_noisy[16,8]`。主评估字段 `Y` 为细网干净散射场。 |
| `data/synthetic/truth/<condition>.npz` | 仅生成复核所用的细网对比度 `fine_truth`、粗网 `truth` 及对应形状。 |
| `data/synthetic/attempts/` | 各次运行真实 UTC 起止时间、版本、单线程设置、正演总 RHS、GMRES 总迭代及最大物理相对状态误差、档案哈希及复算误差、入射能量和噪声幅度。 |

病例名为 `<condition>__<geometry>__s<count>`。Austria 条件为 `austria_eps3p5`、`austria_eps5p0`、`austria_eps7p0`，meta 共用 `object_id=austria`。SRAP 条件沿用源材料 ID。合成留出阵列在所有几何及密度一致，训练未见源和接收均为新物理端口，适合分辨拟合误差与跨端口预测。每次调用 `np.load` 可用 `allow_pickle=False`。

历史一共 20 个同合同 10×20 病例直接保留旧训练测量矩阵。其中 Austria 两个，SRAP 每件三个。另有 Austria 高对比度同角度架构和先前无观测的偏置几何。相关正演仍复算，核对归档测量可由同一物理、对比度和噪声生成。旧噪声列的标准化白噪声分量作为扩增密度时同端口白噪声前缀，矩阵按该病例干净信号范数重标。改变材料或源密度可以改变绝对测量噪声，`stored_delta` 给出其实际范数。

## 复算

从 Inv_SLAM 根目录运行。单进程、单 BLAS 线程。数字环境为 Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1。

```sh
Gaussian/.venv_nn/bin/python \
  .artifacts/hc_cie_parallel_20261129/track3_reciprocity_subspace/prepare_synthetic.py \
  --output .artifacts/hc_cie_parallel_20261129/track3_synthetic_replay
```

可用一个或多个 `--material <condition>` 复算指定已冻结条件。脚本依赖本地 SRAP 队列归档、LA 旧 Austria 归档和 R8 物理源码。有相同源码和历史观测的镜像可设 `INV_SLAM_ROOT`。使用新目录复算以保留当前冻结数组。运行前已存在的旧资料不由脚本编辑。

## 实际验收

生成于 2026-11-29 UTC，单进程墙钟 82.62 s、CPU 71.25 s。共完成 945 次不同的细网物理 RHS、46,111 次 GMRES 迭代，最大状态相对误差 1.998×10⁻⁸。20 个历史训练病例的 E、S、Y 与归档逐元素相等，独立重算 Y 的最大相对差为 4.28×10⁻¹⁵。全部 144 对训练与留出文件及 9 个真值包均通过形状、掩码、数据类型及数组哈希检查，源序和接收矩阵也通过逐密度配对检查。

粗网和细网相对参考能量 10 的最大偏差分别为 9.53×10⁻⁶ 和 4.94×10⁻⁷。训练噪声比相对目标 0.1 的最大绝对偏差为 3.75×10⁻¹⁶。相邻密度共享噪声前缀归一化后的最大距离为 4.31×10⁻¹⁴。训练和留出 Rx 的最近物理距离为 0.05459 m。32² Green FFT 与独立直接公式抽取行的相对差为 9.30×10⁻¹⁶。逐条件正演开销、原观测及输入哈希见[生成回执](data/synthetic/attempts/20261129T073025.555238Z-28315.json)和[验收清单](data/synthetic/verification.json)。
