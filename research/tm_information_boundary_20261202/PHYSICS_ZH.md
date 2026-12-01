# 原频 TM 正演、细网数据和离散核查

四个母几何的最大直径均为 `D=1`。装置尺寸固定在 `[-.6,.6]²`、接收环半径 `.9`。频率网格在同一装置上改变 `k=2π D/λ`。入射角指向来波方向，角 `θ` 对应 `exp[-ik(x cos θ+y sin θ)]`。复时谐约定为 `exp(-iωt)`，实材料 `m∈[0,3]` 对应 `χ=(1+0.05i)m`。全部端口给出复散射场。

## 连续材料和端口

`specimens.py` 给出闭合厚圆壳、分离的强弱圆盘、带偏心双环与弱芯的复合体，以及带缺口和弱嵌入件的非规则多边形。材料幅值由解析形状产生。网格材料是子像素均值，内部、弱对比、空腔和背景的覆盖比例分别保存。主生成格为 `144²`、每格 `9×9` 子像素。`96²`、每格 `11×11` 独立栅格复算相同连续形状，逐孔径测量复场差异。多频新增低端和中高端尺寸分别在 `96²` 和 `120²` 生成。主反演分别用 `32²`（1λ 和 2.5λ）与 `48²`（4λ 和 6λ）。

主数组发射与接收各取 80 个中点方向，`θ=(j+1/2)2π/80−π`。180° 和 90° 用两轴相同的来向范围裁剪，得到 40×40 与 20×20 的配对端口。全环步长 4.5°，按母几何半径计算的最大标称模式数为 `2ka≈37.70`。留出每五格选一个方向并错位，发射偏 `.27` 格、接收偏 `.63` 格。既可评分孔径内未见位置，也可评分留出扇区外的外推。独立源、独立收和双留出各有数组。

每件材料与尺寸生成一个圆复高斯方向。相同方向在各孔径裁剪，重新归一化到 `ρ||Y_clean||F`，`ρ` 取 1%、10% 和 25%。每复观测单位噪声基准 `σ=ρ||Y_clean||F/√M`，实部和虚部使用 `σ/√2`。固定能量意味着噪声服从球面方向抽样，复数隔离观测的方差按这一二阶矩归一。

## 离散与原频导数

`physics.py` 调用 MIMO 无逆消元研究的方脉冲 Galerkin 权重，保留 Hankel 核和 Duffy 自项积分。方脉冲会低通滤掉电大物体的密度变化，72² 在 6λ 的闭壳独立连续对照误差超过 30%。本轮使用修正配置。在每个轴，对 Green 权重施加 `I+L/12+L²/90`，`L` 为一维中心二阶负差分的无量纲模板。其 Fourier 符号与 `sinc(θ/2)⁻²` 的低频泰勒式匹配到四阶。组合相邻模板后保持对称，出入射场取格心点值。物理系数 `k²h²` 吸收进内部 `G` 和接收 `S`。

求解 `u=E+Gq`、`q=(1+.05i)m u`，预测 `Y=(S q)ᵀ`。零材料支撑外由一次 FFT 回传恢复总场，支撑内用密集 LU 或经复算验收的 FFT–GMRES。残差取所有显式求解列在支撑内的最大相对 VIE 残差。接收互易状态按点源从接收端传回。`J(δm) = k²h²(1+.05i) U_txᵀ diag(δm) U_rx`，其中 `U_tx`、`U_rx` 按行存格点总场。代码给出矩阵、乘积与实材料的共轭内积拉回。在 6λ、48² 闭壳的校正算子上，中心差分步长 `2e−5` 的相对偏差约 `7.35e−10`，共轭内积与 FFT/密集传播差异约为双精度舍入量级。

一个沿环位置读数的独立连续圆柱解校验了方法。下表为 0° 入射、16 个环位置的相对复场差。

|电尺寸|修正 48²|修正 144²|
|---|---:|---:|
|1λ|0.369%|0.040%|
|2.5λ|1.628%|0.180%|
|4λ|4.322%|0.397%|
|6λ|7.391%|0.601%|

封存 144² 闭壳的 80/40/20 两轴端口与连续参考直接比较，1λ 的全／半／窄误差为 0.042%／0.056%／0.104%，2.5λ 为 0.189%／0.315%／0.384%，4λ 为 0.392%／0.586%／1.184%，6λ 为 0.726%／1.295%／2.293%。较弱的窄视角散射场使同等绝对误差对应更大的相对值。1% 噪声条件的解释应读对应孔径的模型差异。

形状非圆时使用独立栅格差验收。另有四阶差分 Helmholtz 稀疏求解器，以复坐标 PML 实现辐射条件。它独立求解内部散射场，并通过体电流的 Hankel 积分读取参考环位置。此比较同时受两个离散的误差影响。粗网真值的离散差与观测噪声可处于同一量级或更大，尤其在 1% 和小孔径。按每个孔径的参考散射场范数记录差异，另给粗真值对同一带噪读数的实际残差。

|6λ 母几何|独立 192² 差分 vs 144² 全环|半环|90°|48² 的 90° 差|72² 的 90° 差|
|---|---:|---:|---:|---:|---:|
|闭壳|0.398%|0.695%|1.233%|25.313%|8.358%|
|强弱双盘|0.338%|0.691%|1.860%|19.840%|7.142%|
|偏心多环|0.556%|0.769%|1.156%|22.961%|8.207%|
|非规则复合体|0.442%|0.812%|1.426%|21.801%|8.494%|

主 16 组的两级正演共 32 次 LU、4,352 复右端，335.985 CPU 秒。主细网的最大相对 VIE 残差为 `4.51e−15`。固定的 60 组与额外探测的 2 组共封存 558 个线上文件，已逐件核验嵌套角度、独立留出端点、噪声比例与方向。噪声半径和方向的最大归一差分别小于 `7.8e−16` 和 `5.3e−15`。

## 有限幅材料对

17 对细网材料在各孔径和噪声下得到 153 个条件。其中 53 个条件的公共噪声球相交，1 个对手也适配实验档案中的实际带噪观测。6λ 多环填腔使腔区材料加权 RMS 改变 1.445，三孔径各自相对噪声球的最小公共比例为 17.98%／15.84%／13.93%。这个材料对支持 25% 下的存在性判读。

1λ 非规则复合体的 90°、25% 实际观测同时接受原物体与去除两个弱嵌入件的对手。192² 独立差分复核的原物体和对手残差分别为半径的 0.999976 和 0.999227 倍。结果接近球面，弱区 RMS 差为 0.366，低于两倍 0.20 的区域恢复门。

## 重放

在 Inv_SLAM 根目录使用安装了 NumPy、SciPy 的 Python。生成、粗格差、再细化及固定有限材料对命令如下。每条以 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` 运行可复用原计费合同。

```bash
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/generate.py
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/generate.py --sizes .5,.75,1.25,1.5,1.75,2 --fine-side 96 --check-side 0
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/generate.py --sizes 3,3.5,4.5,5,5.5 --fine-side 120 --check-side 0
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/generate.py --specimen tm01 --sizes .25,.35 --fine-side 96 --check-side 0
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py coarse
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py coarse --sizes 6 --side 72
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py cross --sizes 6
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py continuum
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py derivative --specimen tm01 --sizes 6
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py verify --sizes .5,.75,1,1.25,1.5,1.75,2,2.5,3,3.5,4,4.5,5,5.5,6
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py verify --specimen tm01 --sizes .25,.35
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py witness --specimen tm01 --variant axisym_pair
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py witness --specimen tm02
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py witness --specimen tm03 --specimen tm04 --sizes 1,6 --variant no_weak
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py witness --specimen tm03 --sizes 6 --variant fill_cavity
Gaussian/.venv_nn/bin/python research/tm_information_boundary_20261202/truth_audit.py witness-cross --specimen tm04 --sizes 1 --variant no_weak --aperture 90 --noise .25
```

每件的公共 `online` 文件只含该次带噪端口和固定装置。`truth` 保存连续材料栅格、区域比例、细网主角度总场及洁净场，`heldout` 保存真值的留出端口，`audit` 保存离线对照。有限材料对分别验收实际带噪读数、固定同半径球交集、以及各材料洁净场乘相同噪声率的两球交集。可通过 `truth_audit.compare_material` 对合法替代细材复算全波场，记录与切线预测的差。
