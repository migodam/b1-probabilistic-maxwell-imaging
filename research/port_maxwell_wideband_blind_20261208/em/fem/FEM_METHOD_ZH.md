# 单 PEC 平面的三维 Nédélec 独立参考

采用时间约定 exp(−iωt)，真空波长为长度单位，背景 ε_b=1+0.01i、μ=1。体源 q 在自身立方体内取给定方向除以实际体积。场与波归一化和既有开路有限端口一致。

## 两个离散入口

- `fem_reference.py` 生成贴合目标 ROI、各个有限馈源和 PML 坐标面交线的四面体网格。z=0 与截断外边界满足切向电场为零，另外五面通过复 Cartesian 拉伸接外域。使用同一网格、同一线性泛函 Q 对真材和空场分别求解。ΔZ=−iω Qᵀ(Aχ⁻¹−A₀⁻¹)Q。同时保存全 FEM 空场和独立的带自项体平均镜像空场。电路分析采用同一已校准空场，保留两份空场的差异。
- `scattered.py` 以矩阵形式求散射场，材料与自场仍在三维 H(curl) PML 中求解。每一路有限源的开路入射场 B 另用源立方体 Gauss 积分和 PEC 镜像计算，用 Chebyshev 张量节点重采样到细立方网格并三线性插值。点值检查直接使用更高阶源积分。令 gₚ(v)=∫ΩvᵀχBₚ，Eₛ,ₚ=ω²Aχ⁻¹gₚ。互易性给出 ΔZₚᵩ=iω[∫ΩBₚᵀχBᵩ+ω²gₚᵀAχ⁻¹gᵩ]。读出是复双线性。第一项可在 FEM 四面体直接积分，亦可用独立复合 Simpson 积分。该参考共用物理界面与精确空场模型，材料求解和脉冲 VIE 的离散独立；解析照明的物理来源相同。相同空场不检验实体天线或硬件接入。
- `dev_reference.py` 只接受开发集，按原连续双椭球剖面建立局部复对称矩阵，目标损耗为 (1+0.012i/f)。NGSolve 的坐标表达式与 NumPy 点值逐分量核验。目标有紧支撑和 C³ 过渡，材料评估不借用反演体素表。检查包含扫描频率、曝光材料、馈端体积、自身与独立场的误差。
- `compare_dev.py` 在同一端口/频率/调谐/采集态的原始复功率波域按同极化与交叉极化独立评分。表中每项是独立上三角复分量的 RMS 除以 2×10⁻⁴，保留原始相位和离散与省略反馈两种误差的余弦。只有实际比较的区组能支撑该区组的精度判断。

## 运行环境

在本目录设置 `PYTHONPATH="$PWD/runtime/lib/python3.13/site-packages:$PWD/.."` 后调用项目内 Gaussian/.venv_nn/bin/python。NGSolve 6.2.2608 的 Mac arm64 二进制与 netgen-occt 7.8.1 按 pip --prefix 安装；pip --target 未安装 OCCT 的平台动态库。用 OMP_NUM_THREADS、VECLIB_MAXIMUM_THREADS、OPENBLAS_NUM_THREADS 限制 CPU。资源感知运行器 guard_run.py 跟踪实际 RSS，并在达到指定上限时给出中止回执。

初次 dev0_scatter_linear 使用了对复测试函数额外共轭的试写形式；测试常数 i 的双线性乘积应为 −1。该文件仅留作排错。dev0_scatter_linear_correct 及后续结果显式使用逐分量双线性乘积。原 source/empty 入口在解析 PML 拉伸下改为此形式并重放最低阶后，四端口数值与原结果相同。

局部高阶使用共同的四面体网格。两件光滑开发椭球的紧支撑外表面与内平台边界半轴比例 √0.43 都由 OpenCascade 切入网格，所有子域继续用同一解析连续张量。三阶/四阶加密可只施于介质及其外邻域，其余区域的传播由完整矢量 Helmholtz 方程求解。静态凝聚回代后另外装配未经凝聚的离散算子，逐源检查未设本质边界的全部方程残差。UMFPACK、复对称直接分解和 BDDC–GMRES 的费用各按实际回执记录。Mac 的 RSS 可能低报压缩内存，guard_run.py 以原生物理 footprint 和 RSS 二者的较大值约束运行。

补充面／棱入射场使用同一有限立方孔径的已知 dyadic 解析恒等式。可在张量插值上用各轴二阶结点差分修正原三线性插值，再用独立体源高斯积分抽点核验。场发生器、原始复阻抗、读数噪声与测试态均保持原单位；同一 DUT 空场阻抗不一致时 compare_dev.py 立即拒绝交叉评分。

外部调用使用 `fem_reference.solve(array,(lower,upper),chi_cf,frequency=...)` 求同网格空场和目标场，或调用 `scattered.solve_scattered(array,chi_cf,center,width,f,options,numeric_contrast=chi_np,ellipsoids=geometry)`。后者的选项用 `scattered.reference_options(out,order=2,target_order=3,volume_born=True,condense=True,threads=2)` 建立。array 是含 centers、widths、axes、loss、reference 的 Array；每个立方源与目标支撑应分离且处于 PEC 上方。chi_cf 接受 NGSolve 的 x,y,z,f，返回标量或 3×3 矩阵；chi_np 接受实点坐标数组和频率，返回同一定义的连续张量。`ellipsoids` 仅在显式启用贴肩或局部阶提高时需要给 centers、rotations、radii。通用散射场调用返回开路 ΔZ、Born 项、再散射项和成本；施加新的已知下游终端或持出几何须传入该测量的真实端口合同。
