# 非球内外壁与透射迹前端

非轴对称实心和变壁厚壳已分别通过公开的独立前向核验。\(\ell=9\) 透射迹与独立 Cartesian MFS 的原波差分别为 **\(0.00208\sigma\)**、**\(0.00179\sigma\)**，联合几何与介电切线的差分相对差为 \(3.82\times10^{-10}\)、\(1.12\times10^{-9}\)。这些固定材料资格实验未读盲样本或盲预测。

## 连续物理图

取中心 \(c\)、外半径基值 \(R\)，令 \(\Phi_{\ell m}\) 为归一到 \(\sum_m\Phi_{\ell m}^2=1\) 的实球谐。外界面

\[
r_o(u)=\exp\bigl[\log R+\Phi(u)^Ta\bigr],\qquad
s_o(u)=\nabla_S\log r_o=(\nabla_S\Phi)^Ta .
\]

外形默认使用全部 \(\ell=2,\ldots,L_o\) 模式。中心已自由，所以不把一阶幅值重复当作平移。壳的径向调制以独立 \(\Psi\) 的 \(\ell=1,\ldots,L_t\) 定义

\[
\eta=b_0+\Psi(u)^Tb,\quad p=\frac1{1+e^{-\eta}},\quad
\rho=\rho_{\min}+(\rho_{\max}-\rho_{\min})p .
\]

代码的两个壁模型为

\[
\begin{array}{ll}
\text{ratio}& r_i=r_o\rho,\\
\text{radial}& r_i=r_o-R_*(1-\rho),\
R_*=R\exp\left[-\sum_{\ell=2}^{6}\sqrt{10^{-4}+\|a_\ell\|_2^2}\right].
\end{array}
\]

因为 \(|\Phi_\ell^Ta_\ell|\le\|a_\ell\|_2\)，\(R_*\le\inf_u r_o(u)\)，且 \(0<\rho_{\min}<\rho<\rho_{\max}<1\)。两式均严格满足 \(0<r_i<r_o\)。所有候选带包含同一平滑下界常量，故在较高阶加入零幅值不会移动径向壁。\(L_t=0\) 时，ratio 保持内外壁同形，radial 保持沿星射线的实际厚度恒定。允许 \(L_t\le4\)、\(L_o\le6\)。不完整分带可显式列出 \((\ell,m)\)。形状模式的上界与模式是否启用无关，便于用同一坐标尺度做同伦。外层、内核的介电率允许从实物范围内独立估计，或把空腔固定为 \((1,0)\)。

补充对照使用 \(r_i/r_o=\exp(\mu+\Psi^Tb)\)。若 \(S=\sum_\ell\sqrt{\delta^2+\|b_\ell\|^2}\)，用 logistic 将 \(\mu\) 限于 \((\log\rho_{\min}+S,\log\rho_{\max}-S)\)，则球谐加法公式给出 \(|\Psi^Tb|\le S\) 和全方向径比界。模式盒保证这个区间有正宽度。微分时带常数的导数为 \(\partial_b\mu=(1-2p)\partial_b S\)，内壁半径另外包含 \(r_i\Psi^T\dot b\)。同一公开 ℓ4 壁对照中原比例图和指数图的中心差分为 \(6.12\times10^{-10}\) 与 \(3.14\times10^{-9}\)。指数图在 n05 上受到更窄的安全系数盒限制，未改善盲波。 [高阶壁差分证据](chart_logratio_check.json)

## 精确几何和原波切线

对任一实参数方向，
\[
\dot r_o=r_o(\dot{\log R}+\Phi^T\dot a),\quad
\dot s_o=(\nabla_S\Phi)^T\dot a,\quad
\dot\rho=\rho_\eta\dot\eta,\quad
\rho_\eta=(\rho_{\max}-\rho_{\min})p(1-p).
\]

比例墙有 \(s_i=s_o+(\rho_\eta/\rho)\nabla_S\eta\)。对 \(r_i=r_o\rho\) 作乘积微分，同时保留 \(\rho_{\eta\eta}/\rho-(\rho_\eta/\rho)^2\) 决定的切向斜率微分。径向墙有 \(\nabla_Sr_i=r_os_o+R_*\rho_\eta\nabla_S\eta\) 和 \(s_i=\nabla_S r_i/r_i\)。先微分 \(R_*,r_o,\rho_\eta,\nabla_S\eta\)，再作商法则。这一项包含外形变化对公共半径下界与厚度的关联。两壁独立的真几何均由解析式在同一角积分上求值。

每相的 Maxwell 切向迹在 \(t_\alpha=e_\alpha+s_\alpha u\) 下投影，电、磁两个切向分量按每壁匹配。复传输系统记 \(A(q)a=B(q)\)。一次因子分解先算正解，再用
\[
\dot a=A^{-1}(\dot B-\dot A a)
\]
按方向批量算切线。每一相的折射率微分为 \(\dot n=\dot\varepsilon/(2\sqrt{\varepsilon})\)，保留相内与相外不同波数和材料损耗。移动中心只改变入射与远场移相。输出采用 \(e^{-i\omega t}\)，端口参考阻抗来自冻结八模配置，保留原波映射
\[
W=I-2(Z+I)^{-1},\qquad \dot W=2(Z+I)^{-1}\dot Z(Z+I)^{-1}.
\]
阻抗按同参考的互易测量取上三角。有限截断的互易误差在应用上三角前分别记录，未把变分系统残差混作对真波误差。形状带阶与 Maxwell 角谱截断 \(\ell\) 是两个独立变量。

## 验收结果

一组公开非轴对称实心和一组具有独立非均匀内壁的壳。其形状在 MFS 侧用独立笛卡尔多项式和局部参考标架实现，两组都不使用真波校正参数。参考 MFS 用电与磁两种笛卡尔辅助偶极，极点增量对同一原波直接比对。原波归一尺度取 \(\sigma=2\times10^{-4}\)。

| 公开材料 | 真几何最大半径差 | \(\ell=5\to9\) | \(\ell=7\to9\) | MFS 72→108 | MFS 108 与 \(\ell=9\) | 联合方向中心差分 |
|---|---:|---:|---:|---:|---:|---:|
| 实心 | \(8.33\times10^{-17}\lambda_0\) | 0.04124σ | 0.002027σ | 0.02045σ | 0.002076σ | \(3.82\times10^{-10}\) |
| 非同形壳 | \(8.33\times10^{-17}\lambda_0\) | 0.02664σ | 0.001587σ | 0.01697σ | 0.001786σ | \(1.12\times10^{-9}\) |
| 径向壁结构 | — | 0.01864σ | 0.001151σ | — | — | \(8.15\times10^{-9}\) |

径向壁在 1601 个公开方向取到最小径向隙 \(0.01597\lambda_0\)。解析下界保证全部方向正厚。再打开外壁 \((6,1)\) 和内壁 \((3,-1)\)，联合中心差分相对差 \(4.60\times10^{-9}\)。在三个公开对象上把参数由旧形状图零扩展至六阶，原波不变。所有正解迹残差约 \(10^{-15}\)。上述参考加阶差为数值证据，并未用作任意非星形体的误差定理。

径向函数仅依赖阶 \(\ell\)，与同阶磁量子数 \(m\) 无关。实现按阶求 Bessel／Hankel 函数后广播，缓存装配已求的径向场，通过批量 Jacobian 投影复用。公开 27、38、69 参数单次正解加切线的三组交错中位配对加速为 6.78×、5.12×、3.96×，原波及 Jacobian 与旧装配的差异分别在 \(4.1\times10^{-14}\sigma\) 和 \(8\times10^{-16}\) 内。计时为单 BLAS 线程，同机有其他作业。

## 接口和付费

```python
from chart_front import ChartConfig, bounds, embed, initialize_state, predict, read_state, seed

cfg = ChartConfig(outer_degree=4, thickness_degree=2, shell=True, cavity=(1.,0.))
x = seed(cfg, [cx,cy,cz,radius,eps_real,eps_imag], fraction=.82)
lo, hi = bounds(cfg)
W, dW, counts = predict(x, frequency_ratio, directions, cfg, jac=True)

st = initialize_state(x, frequency_ratio, directions, cfg)
W, _, forward_counts = read_state(st)
_, dW, tangent_counts = read_state(st, jac=True)
```

参数次序为 \([c_x,c_y,c_z,\log R,\Re\varepsilon_o,\Im\varepsilon_o,a,\ b_0,b,\ (\Re\varepsilon_i,\Im\varepsilon_i)]\)。实心省略 \(b_0,b,\varepsilon_i\)，已知空腔省略末二项。固定方向有两种横向互易极化，四个方向给八个模式和 36 条独立复波。`material_at` 在任意笛卡尔点给连续材料，未引入体素拟合近似。

同一个 \(x\) 的 `fun` 和 `jac` 共用一份支撑迹状态。固定八模、\(p\) 个参数时，第一次仅波读取的 `(trace_rhs, trace_factorizations, trace_tangent_rhs)` 为 `(8,1,0)`，续作切线为 `(0,0,8p)`，缓存再读为 `(0,0,0)`。对于 \(p=38\) 的壳，分开读与两次独立重算的波和 Jacobian 逐项逐位相同。实际一次等价公开复测耗时 0.713→0.325 s。

```bash
P=research/nonspherical_trace_20261208
PY=Gaussian/.venv_nn/bin/python
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$PY $P/chart_validation.py --mfs
$PY $P/chart_fast_check.py
$PY $P/chart_state_check.py
```

证据位于 `.artifacts/nonspherical_trace_20261208/chart_validation/`、`chart_timing.json` 与 `chart_state_receipts.json`。只有明确代表相界面且可从共同中心单值径向参数化的问题适用该材料图。不同中心、遮挡折叠、断层、非星形多连通和同相连续梯度需要单独的离散与表示见证。
