# 二维 TE 正演与观测合同

在相同的原频材料盒、粗网算子、复场损失及采集条件下，检验以电位移为变量的约束能否加快高对比有孔目标的盲恢复。采用两个独立 Maxwell 离散，在离线端记录粗网表征误差和细网求解误差。两个物理误差与指定观测噪声分别计量。历史 Track D2 的三维阵列合同提供双留出的口径。本研究所需的二维面内电场、正介电边界、几何空腔真值与每孔径配对噪声同时出现的观测未在实验手册登记。两个校验圆柱与一个圆壳只检验正演，在 16 件成像队列之外。[Track D2 三维矢量阵列](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_large_scale_20261130/track_D/sub2_interleaved_hardware/vector/) · [实验手册](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/)

## 物体、端口与噪声

项目在 2026-12-01 用 [te_acquire.py](te_acquire.py) 的解析曲线生成 16 件独立合成材料。四件偏心或变椭圆度的厚闭壳、四件有不同内轮廓和介质组合的嵌套双环、四件具有不同轮廓和分离圆体的 Austria 风格材料、四件具有变形空腔和副体的不规则复合材料。Austria 风格沿用环和两个分离目标的几何母题，边界和材料值由本轮重新指定。每类正介电材料的主层跨越 $\epsilon_r=3,4.65,6.3,8$，其他层也位于 3–8。背景和空腔为 1。每个物体的几何在首次反演前写入生成器。各材料没有训练权重或标签暴露史。每个物体贡献两个孔径 × 三个噪声视图，96 个 ID 与父物体在 [observations.csv](data/observations.csv) 登记。

真空波长 $\lambda_0$ 为长度单位，$k_0=2\pi/\lambda_0$，$\mu_r=1$，所有材料无耗散。时间约定为 $e^{-i\omega t}$。18 个源是不同入射方向的横向单位场幅平面波 $(-\sin\theta,\cos\theta)e^{ik_0(x\cos\theta+y\sin\theta)}$。36 个接收位于半径 $2.3\lambda_0$ 的圆上，端口只读复散射电场在当地单位切向上的投影。两场分量参与介质内部传播和端口投影。全环拟合有 12 个入射方向与 24 个接收，180 度拟合有 6 个入射方向与 12 个接收，取全环内同侧物理通道的子集。入射幅值逐源相同，总读数随孔径变化。

训练阵列共用一个明确排除的源池与接收池。全环和半环均从不读 6 个预留源或 12 个预留接收中任何一个。主留出是这两池的笛卡尔积，共 72 个复数，两孔径用同一批干净留出值。保留完整离线真值，允许分别核验未见源、未见接收及两者同时未见。每个物体使用一个确定性且独立的复高斯噪声抽样。对两孔径分别缩放同一抽样，让拟合域 $\|Y-Y_0\|_F/\|Y_0\|_F$ 达到 5%、10%、20%。两孔径共享端口保留同一噪声方向，各自具有达到指定相对噪声所需的尺度。轨迹内所有算法读同一个保存数组。

## 两个独立正演

### 观测参考

[te_fvm.py](te_fvm.py) 以 $H_z$ 为未知量，并把磁场乘以自由空间阻抗，从而让磁场的归一化单位与电场相同。介质内求解

$$
\nabla\cdot(\epsilon_r^{-1}\nabla H_z)+k_0^2H_z=0,\qquad
\frac{\mathbf D}{\epsilon_0}=\frac{i}{k_0}(\partial_y H_z,-\partial_x H_z),\qquad
\mathbf E=\frac{\mathbf D}{\epsilon_0\epsilon_r}.
$$

共享边面通量进入相邻两个控制体时符号相反。对跨材料界面的边，在连接两 $H_z$ 节点的线段方向积分 $\epsilon_r$，取倒数后在截面方向平均，解析材料函数提供子格值。散射求解用系数之差乘解析入射作为紧支撑源，在 PML 内使用拉伸坐标和外侧齐次终止。放大至接收附近的外网格与三次样条导数共同给出真空端口复 $E$。细参考在反演方域内每 $\lambda_0$ 有 113 个间隔，外侧逐步放宽到 2.5 倍。接收在 PML 起点 $2.48\lambda_0$ 以内，PML 设计厚度 $1.05\lambda_0$。稀疏复双精度 LU 同时复用 18 个右端。位移面通量由总 $H_z$ 的离散旋度构成。其控制体净通量残差验证离散散度与旋度配合达到舍入精度，解析圆柱测试再独立验证开放边界散射、两分量相位和界面传输精度。[拉伸坐标 PML 原论文](https://doi.org/10.1002/mop.4650071304)

### 盲反演及拟合端口复算

[te_operator.py](te_operator.py) 在边长 $2\lambda_0$ 的 24² 方域格心上使用两个电场分量。细正演轴节点与粗反演格心不重合。粗网以面积等效圆盘脉冲积分连续二维外向 Green 张量 $G=(k_0^2I+\nabla\nabla)g$，其中 $g=iH_0^{(1)}/4$。每个空间偏移块含 $G_{xx},G_{xy},G_{yy}$。格心自块使用分布恒等式 $\operatorname{tr}G=k_0^2g-\delta$。对于半径 $a=h/\sqrt{\pi}$ 的圆盘，每个对角元恰为 $i\pi k_0aH_1^{(1)}(k_0a)/4-1$，交叉元因对称性为零。物理格与卷积格之间补零，FFT 执行有限域 Toeplitz 线性卷积。粗算子离散 $E=E^{inc}+G((\epsilon_r-1)E)$。离线复算也可在同一格子材料上重新调用独立的细 $H_z$ 通量求解。[以电位移变量重写体积分的三维 EFDLM 原文](https://www.ece.nus.edu.sg/stfpage/elechenx/Papers/Yin_TAP_2022.pdf)

粗网在线合同只有实标量 $1\leq\epsilon_r\leq8$，并保留整幅方域材料自由度。格心电场与介电常数乘积的离散法向跳跃和散度可作独立诊断。只有明确构造了共享法向面的变量才直接约束离散法向连续。

## 参考精度与复现

[te_analytic.py](te_analytic.py) 用独立的 Fourier–Bessel 展开逐角阶匹配 $H_z$ 与 $\epsilon_r^{-1}\partial_rH_z$。根据同一 $(E_x,E_y)$ 重建式同时对比圆上切向和径向复场。113 点每波长细参考的切向相对误差为 0.713%（$\epsilon_r=3.9$ 圆柱）、1.795%（$\epsilon_r=6.3$ 壳）、1.914%（$\epsilon_r=8$ 且靠近共振的圆柱）。粗网对应 17.05%、44.18%、165.13%。更换 PML 参数后细网误差在 0.001 个百分点打印精度内相同。16 件成像物体另对三源、全部 36 接收以 89 点每波长重算。与正式 113 点网格相比，逐物体端口差为 0.322%–0.819%，中位 0.467%。18 源参考求解的方程相对残差最大为 $6.80\times10^{-13}$，位移净通量相对残差最大为 $7.66\times10^{-17}$。16 件生成及配套复核共用 146.45 CPU 秒，各对象实测墙钟合计 317.49 秒。

用 24² 的准确面积平均材料重放原频，取得的干净复端口误差中位数为全环 19.33%、半环 15.59%、双留出 20.17%。强介电跃迁和共振附近误差显著更大。逐件误差见 [oracle_mismatch.csv](results/oracle_mismatch.csv)。这些数字对应固定材料标签的端口差，不能充当对材料盒内最优拟合的下界。

针对四个预先指定的 $\epsilon_r=8$ 物体，另外核算 36² 与 48² 面积平均材料的端口差。004、008、012、016 的双留出差从 24² 的 95.03%、91.96%、28.92%、56.34%，降为 36² 的 63.40%、69.05%、22.30%、37.88% 和 48² 的 48.75%、55.83%、17.54%、26.80%。36² 对照只改逆网格，八个 10% 噪声拟合视图逐键复核，除网格标量外均与原训练数组完全相同。[36² 物理复核](diagnostics/grid36/oracle_mismatch.csv) · [48² 物理复核](diagnostics/grid48/oracle_mismatch.csv) · [36² 重用观测登记](diagnostics/grid36/reused_observations.csv)

把相同的 24² 面积平均材料输入细 $H_z$ 求解，四件物体的双留出误差分别为 27.00%、52.71%、46.28%、47.56%。面积平均造成的材料表征误差与粗正演误差会互相放大或抵消，012 的两次结果显示了抵消。[独立细网复核](diagnostics/high_contrast_reference_grid_replay.csv)

- [data/train](data/train/) 每个视图一个 `case_id` 文件。只有复数据、端口、波数、格点、材料盒、观测 ID 与噪声水平。矩阵轴顺序为接收、入射。
- [data/offline](data/offline/) 每个物体一个参考文件，`truth` 为粗格面积平均 $\epsilon_r$。`material_fraction`、`cavity_fraction` 是 24×24 子格积分比例。另有体元全内部、体元全空腔、背景与混合介质掩码，完整干净场、噪声抽样和固定留出。
- `data/field_reference` 提供所有入射方向的细参考交错两分量总 $E$。`total_ex_staggered` 的空间维序为 $(y_{\mathrm{mid}},x_{\mathrm{node}})$，`total_ey_staggered` 为 $(y_{\mathrm{node}},x_{\mathrm{mid}})$。各自维序均为 $(y,x,\mathrm{source})$。此大体积文件可从生成器重现。
- [forward_environment.json](data/forward_environment.json)、[每物体求解回执](data/metadata/)、[解析校验](data/analytic_validation.json) 和 [采集核查](data/acquisition_audit.json) 保存设备、实际 CPU/墙钟、残差、网格差和噪声再核结果。

在项目根以有 NumPy 与 SciPy 的 Python 运行。历史结果用另一个输出路径保留。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
study=research/d_cie_flux_inversion_20261201
python "$study/te_acquire.py" --mode all --convergence --output "$study/reproduced_data"
python "$study/audit_acquisition.py" "$study/reproduced_data"
python "$study/te_replay.py" "$study/reproduced_data" "$study/reproduced_oracle_mismatch.csv"
```
