# 实测交叉极化复波要偏离多少，才会改变 210 秒的胜负？

**两件实物的结论对误差方向很敏感。** 主时钟下，神经场 B 都比纯物理 C 和局部平滑 D 更准。最接近翻转的是 CubeSpheres 上 B 对 C，误差相差 **0.198 个百分点**。三频实测复波沿最不利方向偏离 **1.380%** 就能打平。若误差只能是一个共同复增益，至少要偏离 **6.034%**。若只允许共同相位旋转，最近打平角是 **−10.497°**。TwoCubes 上 B 对 C 的差距更大，任意共同相位旋转都不能打平。

**换成共同步数，B 仍赢 D，却两次都输给 C。** TwoCubes 上 C 的优势只需 0.868% 的最不利加性扰动就能抹平。对异机历史 T4 的比较更应谨慎，TwoCubes 上 B 仅领先 0.123 个百分点，0.460% 的最不利加性误差或 +1.054° 的共同相移都能使两者打平。

这里检验的是**固定两条预测后，共同的实测参考波到排序边界有多远**。每个半径都取该误差模型下最能改变胜负的方向。达到同样大小的其他扰动未必能改变排序。现有数据没有给出仪器实际漂移、误差协方差或重复测量分布，不能据此估算翻转概率。

![两件实物的十组比较。主时钟 B 全胜，同步数 B 均输 C、均赢 D。标出任意加性、分频复增益、共同复增益半径和最近相位打平角。](margins.png)

[三臂原始报告](../../fresnel_strict/REPORT_ZH.md) · [端点与计时](../../fresnel_strict/summary.csv) · [数值结果](margins.csv) · [全部打平验证](witnesses.csv) · [可单独复算的脚本](recheck.py)

## 样本与比较边界

原始数据由 Institut Fresnel 发布。采用 [Geffrin 与 Sabouroux 实验的 IOP 官方处理版及原评分约定](../../fresnel_strict/HANDOFF_ZH.md)。两个完整观测 ID 为 `fresnel3d_TwoCubes_iop_processed` 与 `fresnel3d_CubeSpheres_iop_processed`。每件实物有 7.50、7.75、8.00 GHz 三个带外交叉极化 TP 频点，各 2,187 个复数。按频率、发射方位与极角、接收方位、极化五列键一对一对齐 6,561 项。误差以三频拼接后的相对二范数计算。**独立单位只有两件已曝光实物，新增实物为零**。频点、通道、方法和时钟都属于同件配对条件。

- B 是物理更新中的连续坐标神经场，C 是纯物理 DBIM–LM，D 用固定局部平滑替换 B 的神经场。原在线求解使用同极化 PP。这里不读取拟合数据、材料或求解中间态，不重新求解，不拟合增益，不选择端点。
- 主时钟计入三频复波写出。按 B、C、D 排列，TwoCubes 的终点为 203.913、201.214、180.414 秒，CubeSpheres 为 200.113、185.075、197.044 秒。[完整成本表](../../fresnel_strict/costs.csv)保留求解、写出和补算的边界。
- 共同步数沿用既定诊断终点，TwoCubes 取 3 次细网更新，CubeSpheres 取 4 次。CSV 的 `step` 序号含种子，分别为 4 和 5。补算较早端点的 TP 属于原离线诊断，不能替代 210 秒主结果。
- 仅另列[历史 T4 的 24³ DBIM 续推](../../../port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv)。两份封存波均按 6,561 个完整物理键对齐，复算 TP 相对误差为 54.5521%、54.1547%，与公开值一致。其 210 秒为名义拟合预算，记录总耗时为 220.666、220.674 秒。异机异时钟结果只比较预测，不比较速度。

## 十组固定比较

误差列与半径列均以百分数表示。差值为对照误差减 B 误差，单位为百分点，正数表示 B 获胜。相位列给出绝对值最小的有符号角度，正号按 \(y'=e^{i\theta}y\) 定义。每一行单独计算，扰动方向可以不同。

|条件|实物|对照|对照误差|B 误差|差值|任意加性|分频复增益|共同复增益|仅共同相位|
|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|
|210 秒|TwoCubes|C|69.557|54.429|+15.129|20.176|45.789|45.971|无解|
|210 秒|TwoCubes|D|56.018|54.429|+1.589|4.816|8.322|8.341|−13.185°|
|210 秒|CubeSpheres|C|47.865|47.668|+0.198|1.380|5.746|6.034|−10.497°|
|210 秒|CubeSpheres|D|50.513|47.668|+2.846|14.087|23.699|23.836|+14.219°|
|共同步数|TwoCubes|C|54.193|54.429|−0.236|0.868|1.945|1.948|−2.564°|
|共同步数|TwoCubes|D|54.868|54.429|+0.439|1.907|3.352|3.358|−3.955°|
|共同步数|CubeSpheres|C|49.869|50.080|−0.211|1.761|5.867|5.908|+19.034°|
|共同步数|CubeSpheres|D|50.513|50.080|+0.434|6.084|20.792|20.875|+17.749°|
|异机参考|TwoCubes|T4|54.552|54.429|+0.123|0.460|1.233|1.234|+1.054°|
|异机参考|CubeSpheres|T4|54.155|47.668|+6.487|17.518|30.771|30.902|+19.503°|

三频结果可能掩盖局部分歧。主时钟的 CubeSpheres 上，B 对 C 的三个归一化平方误差差值依次为 +0.001594、+0.000939、−0.000643。8.00 GHz 单独看是 C 更准。TwoCubes 的 B 对历史 T4 则为 +0.001464、−0.001734、+0.001614，7.75 GHz 的反向贡献使总差距缩小。这里每项都除以同一个三频实测能量，可直接相加。[逐频分解](tone_terms.csv)保留全部 30 项。

## 从平方误差差值推导边界

令 \(a\) 为对照预测，\(b\) 为 B 的预测，\(y\) 为共同的三频实测向量。采用 \(\langle u,v\rangle=u^H v\)，即第一项取复共轭转置。记 \(Y=\|y\|^2>0,\ d=b-a,\ A=\|a\|^2-\|b\|^2,\ c=\langle d,y\rangle\)。把两项平方展开后，公共项 \(Y\) 消去。

\[
\begin{aligned}
S(y)&=\|a-y\|^2-\|b-y\|^2\\
&=\|a\|^2-2\operatorname{Re}\langle a,y\rangle+Y
 -\|b\|^2+2\operatorname{Re}\langle b,y\rangle-Y\\
&=A+2\operatorname{Re}c,\\
S(y+\eta)&=S(y)+2\operatorname{Re}\langle d,\eta\rangle .
\end{aligned}
\]

两条相对误差使用相同非零分母，开方和除以该分母都保持排序。故 \(S>0\) 表示 B 获胜，\(S=0\) 表示打平。即使用扰动后的 \(\|y+\eta\|\) 作评分分母，非零时仍然成立。下文扰动半径统一按原始参考归一，\(\rho=\|\eta\|/\sqrt Y\)。[旧评分器](../../fresnel_strict/score.py)中的 `delta_squared` 采用相反次序，等于 \(-S/Y\)。

### 任意联合复加性误差

打平要求 \(2\operatorname{Re}\langle d,\eta\rangle=-S\)。由柯西不等式，

\[
|S|\le 2|\langle d,\eta\rangle|\le2\|d\|\|\eta\|.
\]

取 \(\eta_*=-Sd/(2\|d\|^2)\) 同时满足约束并取等，故 \(\rho_{\rm add}=|S|/(2\|d\|\sqrt Y)\)。令 `additive_coefficient` 乘 \(b-a\) 即可重建此向量。这里允许跨方向、跨频率的任意协同误差，包含高度对准预测差的扰动。

### 共同与分频复增益

把三频拼接向量作为一组，或按频率分成三组。每组用同一个复数误差 \(e_j\)，令 \(y'_j=(1+e_j)y_j\)。写 \(n_j=\|y_j\|^2>0,\ c_j=\langle d_j,y_j\rangle\)，则

\[
\|\eta\|^2=\sum_j n_j|e_j|^2,\qquad
S(y')-S(y)=2\operatorname{Re}\sum_j c_je_j .
\]

令 \(D=\sum_j |c_j|^2/n_j\)。对 \(c_j/\sqrt{n_j}\) 和 \(\sqrt{n_j}e_j\) 使用柯西不等式，得 \(|S|\le2\sqrt D\|\eta\|\)。取

\[
e_j^*=-\frac{S\overline{c_j}}{2D n_j},\qquad
\sum_j c_j e_j^*=-\frac S2,\qquad
\|\eta_*\|^2=\frac{S^2}{4D}.
\]

因此 \(\rho_{\rm gain}=|S|/(2\sqrt{YD})\)。单组时为 \(|e^*|=|S|/(2|c|)\)。三组时为按实测能量加权的均方根，不能将它读成每个频点允许的最大偏差。[复增益系数](gain_errors.csv)列出每组误差的实部、虚部、模长，以及 \(1+e_j\) 的模和相位。允许的误差方向依次收窄，必有 \(\rho_{\rm add}\le\rho_{\rm 分频}\le\rho_{\rm 共同}\)。

### 只旋转共同相位

若 \(y'=e^{i\theta}y\)，则

\[
S(\theta)=A+2|c|\cos(\theta+\arg c),\qquad
\min_\theta S=A-2|c|,\qquad \max_\theta S=A+2|c|.
\]

当 \(|A|>2|c|\) 时无实根。主时钟 TwoCubes 对 C 恰属此类，最小 \(S(\theta)/Y=0.155287>0\)。其余九对满足 \(|A|<2|c|\)。对两个根

\[
\theta_\pm=\operatorname{wrap}_{[-\pi,\pi)}
\left(-\arg c\pm\arccos\frac{-A}{2|c|}\right)
\]

取绝对值较小者。对应的相对半径为 \(|e^{i\theta}-1|=2\sin(|\theta|/2)\)。共同相位是共同增益的子集，故有解时该半径不小于共同增益半径。这里仅旋转实测参考。将预测与参考同时乘同一单位相量会保持误差不变。

退化情况下，原本打平则最小半径为零。若 \(S\ne0\) 且 \(D=0\)，所限增益不能打平。若 \(c=0\)，相位对差值没有作用。若 \(|A|=2|c|\ne0\)，相位恰能达到打平但不穿越。当前数据没有这些退化情形。

## 数值核验与复算

**10 对固定预测有 39 个有限打平解，另有 1 个纯相位无解。** 将每个扰动代回原 6,561 维复波，两项平方误差差的绝对值除以 \(Y\) 后最大为 \(7.22\times10^{-16}\)，直接范数与解析半径最大差为 \(2.78\times10^{-16}\)。对全部有限解，沿相同扰动方向走到 99% 时原胜者仍胜，走到 101% 时顺序翻转。相位模型按角度比例旋转。无解项用两个相位极值直接复核。原八组的三类半径及原始分数均与[已发配对表](../../fresnel_strict/paired.csv)在绝对误差 \(10^{-11}\) 内一致。

**只用公开表核算。** 在本目录下载 [margins.csv](margins.csv)、[tone_terms.csv](tone_terms.csv)、[gain_errors.csv](gain_errors.csv)、[witnesses.csv](witnesses.csv) 和 [recheck.py](recheck.py)，运行下列命令。只用 Python 标准库，从汇总内积独立复算半径、边界和两侧符号。相位用半角代换 \(q=\tan(\theta/2)\) 得到的二次方程 \((A-2\operatorname{Re}c)q^2-4\operatorname{Im}c\,q+A+2\operatorname{Re}c=0\) 核验。表格检查不能代替原波来源复核。

```sh
python3 -B recheck.py
```

**从封存复波重建。** 运行 [margins.py](margins.py) 需要 NumPy、Matplotlib 和中文字体，沿用[三臂归档](../../fresnel_strict/HANDOFF_ZH.md)与[历史归档](../../../port_maxwell_full_audit_remediation_20261211/HANDOFF_ZH.md)的原目录。脚本只写本目录。项目根下执行

```sh
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
nice -n 19 python3 -B "$U/native/fresnel_margin/margins.py"
python3 -B "$U/native/fresnel_margin/recheck.py"
```

输入限于以下文件。

1. `research/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel_strict/{summary,paired}.csv` 与 `research/port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv`。
2. `.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212/fresnel_strict/` 下的 `primary_sealed.json`、`all_sealed.json`，以及 `target-{01,03}/{B,C,D}/primary.npz`。共同步数与主终点不同时读取对应 `common.npz`，只取 `keys` 和 `waveform`。
3. `.artifacts/port_maxwell_gpu_fresnel_20261207/` 下的 `raw/{TwoCubes,CubeSpheres}_TP.exp`，只用物理键与 IOP 官方复波列的三频子集。历史对照取同目录中 `colab_t4/fresnel_verified_sealed/iop_processed/target-{01,03}/dbim_continuation/{sealed_receipt.json,prediction.npz}`。

本次重算使用低优先级、单线程 CPU，读取和分析约 0.17 秒，连同临时字体缓存与制图共 8.54 秒墙钟、0.70 秒 CPU。均为离线评分成本，不计入既有实物求解时钟。导出文件不含 TP 原波、材料或经改动的预测。
