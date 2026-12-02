# Gate 0 算子与正演复现

[冻结前向条件与直接参照](FORWARD_REFERENCE_ZH.md) · [当前完成范围](SUMMARY.json) · [全谱统计表](EXACT_SPECTRA.csv)

## 物理变换

记 \(A=G_D+i\gamma I\)、\(B=G_D-i\gamma I\)、\(H=(G_D-G_D^*)/(2i)\)。原方程给 \(w_-=S w_+\) 及 \(\psi=(S-I)E_{\rm inc}+SU\psi\)。从 \(\psi\) 解 \(AJ=\psi\) 后端口为 \(G_SJ\)，故延拓接收算子作用为 \(G_S A^{-1}\)。对同一原物理直接解的 \(J\)，解码中的移位求解、散射律和复端口分别检查。8² 上另直接求全 \(I-SU\) 系统，由第二条数值路径检查等价性。与原 VIE 的证据覆盖离散正演。本轮圆形离散支持的材料等级为同一实验族的配对条件。

在 \(e^{-i\omega t}\) 合同下，\(A^*A-B^*B=4\gamma H\)。因此 \(U^*U=I-4\gamma A^{-*}HA^{-1}\)，计算 \(H v=\ell (A^*A)v\) 给出完整 \(1-4\gamma\ell\) 奇异值平方。用这一广义 Hermitian 铅笔记录未舍入到 1 的平方差 \(-4\gamma\ell\)。只给定辐射半正定条件可以推出非扩张。需要 \(H\succ0\) 才能在给定有限维问题推出严格范数小于 1，且有限分辨率可能令裕量远小于双精度有效判别。对材料，\(|S|^2=[(1-\gamma\operatorname{Im}\chi)^2+(\gamma\operatorname{Re}\chi)^2]/[(1+\gamma\operatorname{Im}\chi)^2+(\gamma\operatorname{Re}\chi)^2]\)。测试中的正损耗格耗散，无损格与背景格的材料反射等模。传播和材料的正虚部符号相容。翻转传播移位会把 U 换为逆，此时最大的增益等于正向最小奇异值的倒数。

二维 TE E-pulse 的功率配对是均匀胞面积 \(h^2 I\)，场电流均用两分量胞心电场坐标。共同常数不会改变谱范数或奇异值。辐射平面波在此正规化下投影到横向向量 \(t=(-\sin\theta,\cos\theta)\)。TE RT0 使用共享法向迹及 \(\chi/(1+\chi)\) 材料映射，另需构造兼容的离散功率配对和端口律。

## 精确全谱与内外采样

固定区域的卷积矩阵由仓库签名格点差核生成，有限视窗和非周期边界完整保留。x/y 反射的正负子空间正交。等反射奇偶的两个象限子空间可继续按对角线交换拆分，另外两个奇偶区块由交换给出同谱。TE 反射同时改变被反射电分量的符号，交换也交换 x/y 分量。结果按重数重新拼成全空间每个奇异值和特征值。8² 的六个算子分别同不分块的 H 特征值、U 和 A 的直接 SVD 交叉检查。DIR3 档案 32² 也直接复核了 1024×1024 的全矩阵。浮点精度按复双精度报告。单个 spectrum NPZ 中含四个升序全长度数组 \(H\) 频谱、\(U\) 奇异谱、\(\sigma(U)^2-1\) 和 \(A\) 奇异谱。时间、内存、数值对称性和原矩阵验证误差在同名 JSON 中。

- **tm_disk** 是原胞心目标和完整源圆盘形状因子的 TM，含原 Hankel 自项。标准等面积圆盘 Green 与这一合同一致。
- **tm_pulse9** 原内区核以方格对方格平均，接收默认是 3×3 Gauss 九点求积。九点是端口积分，内核使用仓库已有的近远自项各自规则。
- **tm_point_offdiag** 是原信息边界工具的另一 disk 选项。完整圆盘形状因子只在自项虚部中保留，非对角取点核。若 \(c=2J_1(ka)/(ka)\)，其 \(H=\frac{(kh)^2}{4}(J_0(k|r_i-r_j|)+(c-1)I)\)。有限差分电流给出负向和放大见证。
- **tm_deconvolved** 在 Galerkin 角谱上还乘以两个轴向正滤波因子 \(1+s/12+s^2/90\)，其中 \(s=2-2\cos(kh d_{\rm axis})\)。精确积分的角权非负，实际求积保留单独差异。DIR3 公开材料和无损派生实验的档案核逐元素一致，且同 TMOperator 再生核逐元素相同。保存的角向标签为 2.5λ，实际传播方形 ROI 为 3λ。
- **te_disk** 和 **te_square** 是原 TEOperator。前者形状因子给正横向 Gram。后者不同自项与非对角积分规则留下正对角移位，在部分粗网格分辨得到小于 1 的实际范数。随细化移位迅速降到数值容差。

[2.5λ 谱图](spectra_n32_l2p5.png) · [8λ 谱图](spectra_n32_l8.png) · [正演曲线](forward_curves.png) · [显式符号见证](sign_witness.json) · [档案闭壳](tm01__d2p5__a360__n10__archived_spectrum.json)

## 大网的有界计算

bounded 目录用同一有限 \(A^*\) 的分块 LU 解角谱矩阵 \(W\)。以 \(WW^*\) 代近 \(H\) 时，从 \(W^*W\) 及 \((A^{-*}W)^*(A^{-*}W)\) 提供全维填充谱。保留 \(H\) 与离散角谱 Gram 的全部签名格点差行和上界。由 Weyl，\(H\) 各特征值偏差至多为该差异，TE square 的 H 常数对角校正单独加入。U 的平方谱误差界还包含 U 计算中省略的该校正，并乘 \(4\gamma/\underline{\sigma}_{\min}(A)^2\)。该界针对离散核替换误差，数值计算未做向外舍入。重叠的 TM 方格 128²、1λ 案实测 H 谱差值为 5.33e−15，超过核差界 3.47e−15 约 1.86e−15。U 平方谱差值仍被相应界覆盖。后续重叠案在 bounded_crosscheck.json 复核。最大的 A 奇异值由实际 FFT 正规算子的 Ritz 值和残差提供。最大 Ritz 残差小并不单独认证它是最大的特征值。条件数同时另存分母夹逼与基于行和的宽区间。bounded 输出是有界计算和独立 Ritz 验证。

## 运行

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
BIN=Gaussian/.venv_nn/bin/python
AUDIT=.artifacts/operator_fixedpoint_isp_20261202/spectrum

"$BIN" "$AUDIT/audit.py" --n 8 --width 2.5 --validate --forward --steps 80 --out "$AUDIT/validation"
"$BIN" "$AUDIT/audit.py" --variant tm_disk tm_pulse9 te_disk te_square --n 32 48 64
"$BIN" "$AUDIT/audit.py" --variant tm_disk tm_pulse9 --n 96 128
"$BIN" "$AUDIT/audit.py" --variant tm_point_offdiag tm_deconvolved --n 32 --width 2.5 8
"$BIN" "$AUDIT/archived_dir3.py"
"$BIN" "$AUDIT/sign_witness.py" --n 32 --width 2.5 8
"$BIN" "$AUDIT/audit.py" --variant tm_disk tm_pulse9 --n 32 48 64 --skip-spectrum --forward --steps 300 --seconds 2
"$BIN" "$AUDIT/audit.py" --variant tm_disk tm_pulse9 --n 96 128 --skip-spectrum --forward --shift fft_gmres --steps 100 --seconds 1
"$BIN" "$AUDIT/audit.py" --variant tm_disk tm_pulse9 --n 32 --width 1 2.5 8 --gamma .2 --skip-spectrum --forward --steps 300 --seconds 2
"$BIN" "$AUDIT/bounded_large.py" --n 96
"$BIN" "$AUDIT/bounded_large.py" --n 128 --angular 192
"$BIN" "$AUDIT/bounded_large.py" --variant tm_pulse9 --n 128
"$BIN" "$AUDIT/summarize.py"
~~~

Python 3.13.13，NumPy 2.5.3、SciPy 1.18.1 和 Matplotlib 3.11.1 使用当前 Inv_SLAM 虚拟环境。BLAS 与 LAPACK 使用 Accelerate。Apple M4，物理内存 24 GiB，单个任务设单线程，批次之间曾并行。实际墙钟和 CPU 时间均保存。复算一张谱时传单个 variant、n 和 width。已有谱的 JSON 用于断点跳过。前向内部参照和各步收据独立保存。宽网 FFT 内解与小网块分解从原成本和后向残差上可以区分。当前覆盖以 SUMMARY.json 的确切缺项为准。
