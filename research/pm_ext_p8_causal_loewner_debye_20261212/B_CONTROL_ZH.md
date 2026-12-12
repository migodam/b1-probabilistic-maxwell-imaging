# B 补充诊断　用真材料分离色散和离散误差

2026-12-12，观测生成后追加，在本诊断首次计算前确定。仅当 12 份主实验预测均已封存时，才读入私有真值并重放。所得结果不参与求解、选模或改动主表。

对每件的 24³ 材料和 12³ 投影分别做两种替换。以 2.4、3.0、3.6、4.2 GHz 四点等权、每个体素的复相对介电常数平方误差最小为准。设 $t_f=3/f$，$x_f=2\pi f\,10^9\tau$，$d_f=1/(1+x_f^2)$，$\sigma_0=2\pi\cdot 3\cdot 10^9\epsilon_0$，上划线表示四频均值。

- **有限带常复** `constant` 直接取 $\overline{\epsilon_r}$，4.6 GHz 沿用这个值。
- **纯欧姆** `ohmic` 令 $\Delta\epsilon'=0$，$\epsilon_\infty'=\epsilon_\infty+\overline d\,\Delta\epsilon$，$\sigma_s'=\sigma_s+\sigma_0 \Delta\epsilon\,\overline{t x d}/\overline{t^2}$。这是分别向实常数与 $i t_f$ 正交投影的解，对被动材料保持非负电导率。它还给出了沿 Fisher 近零方向抹去整项弛豫强度的物理对照。

应用该件真实的同次负载公差和对应网格的原 Maxwell 算子，比较替换后与**同网格**原 Debye 的洁净复波。另列原 Debye 的 12³ 与 24³ 之差 `grid`。所有差值分别给训练频段、单独四频、H1、H2 和 H12。训练与 H2 按主动口上三角，其余为开放探头全部读数。复 RMS 除以 $\sqrt2\sigma_{\rm real}$，以及相对原洁净散射波的 L2。RMS 小于一个复噪声标准差不代表所有观测联合无法区分。真值投影仅最小化**介电常数**误差，不保证最小波误差，不能作为反演优劣下界。

运行 `python b_control.py`。逐件数据为 [b_check_dispersion.csv](evidence/b_check_dispersion.csv)，共享算子与逐次正演费用为 [b_check_control.json](evidence/b_check_control.json)。重放波保存在 `b/checks/b_control_waves.npz`。计算墙钟、进程 CPU、全波右端计数都与在线试验分开。
