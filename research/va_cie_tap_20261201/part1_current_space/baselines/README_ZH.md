# SOM 与 CSI 复现入口

两臂用于核对 CIE 的材料恢复和真实端口预测，比照同一训练观测、实材料盒、材料初值、弱平滑与 TV、更新上限和原频全波选点。

令 $P_s$ 为第 $s$ 个源的训练接收矩阵，$y_s$ 为同一组训练端口的观测。两臂按逐源 PR+ 和固定材料的二次精确线步交替更新辅助电流和材料。弱先验 $R$ 同时用于三步有盒材料更新和候选选点。内部更新目标为

$$
\tfrac12\sum_s\frac{\|P_sJ_s-y_s\|^2}{\|y_s\|^2}
+\tfrac12\sum_s\frac{\|J_s-\chi\odot(B_s+G_0J_s)\|^2}{\|B_s\|^2}+R(\chi).
$$

- **SOM** 沿用 Track D2 的单重接收子空间。每种训练掩码以其实际接收行做截断奇异分解，最多保留五个稳定模式，固定可见分量 $J_{d,s}$。自由电流覆盖其完整正交补，包含弱辐射模式及接收零空间。所有源的掩码相同时共享一次分解，源相关时仅完全相同的掩码共享。PR 方向连续跨越记录边界。 [作者公式综述](https://archive.intlpress.com/site/pub/files/_fulltext/journals/maa/2010/0017/0004/MAA-2010-0017-0004-a006.pdf) · [Track D2 实现](../../../hc_cie_large_scale_20261130/track_D/sub2_interleaved_hardware/fresnel/invert.py)
- **CSI** 沿用 R6 已可执行的 `method='csi'` 合同。初始辅助电流为零，随后使用完整像素电流和无损状态方程。每 300 步重置 PR 方向，保留当前材料与电流。逐源固定归一化和盒内加法先验属于 R6/本轮共同合同适配。材料更新与 SOM 使用同一原版 GPU 模块。 [CSI 作者综述](https://www.jpier.org/issues/volume.html?paper=0106113) · [R6 参考实现](../../../research_max_struct_r6/src/mature_cie_observed.py)

生产预算为三段各 300 步，每 50 步、初值和阶段末对当时材料做原频全波审计。与 CIE 共用 `engine.shared` 的训练目标及审计资格。回执中的 `first_delta_below_1e3` 和 `first_delta_below_1e3_by_stage` 给出观察到的首个开方门，完整程仍继续。SOM 的 $gamma$ 是暗电流在任意正交补基下的坐标，其范数等于像素暗电流范数。CSI 的 $gamma$ 直接为像素电流。逐源分母取上一步范数平方，计算时使用 $10^{-300}$ 数值下界。首步不用于判门，CSI 每个重启阶段的首步也不用于判门。

从本轮目录导入 `from baselines.classical import run_timed`，以训练数据载入的 `case` 调用 `run_timed(case, 'som', budget=budget)` 或 `run_timed(case, 'csi', budget=budget)`。返回材料、回执、轨迹数组。`candidate_chi`、`candidate_training_prediction` 和逐源原方程残差按 `candidate_step` 对齐。截取共同墙钟时，以实际已完成且合格的审计目标选最小值。等目标保留先完成的候选。训练数据外的场和材料真值只由独立评分流程读取。

本地数值检查使用独立构造的 6² 标量 TM 样例。四个短程由两臂和两类掩码交叉组成，每个短程执行 12 步。SOM 的接收分解、正交投影、两臂的首步梯度及线步与独立 NumPy 计算一致。28 个原频候选均通过状态审计，直接复算的目标最大绝对差为 $1.11\times10^{-16}$，原方程最大逐源相对残差为 $4.30\times10^{-16}$。改变未观测格的哨兵值，全部候选材料逐元素不变。极短墙钟回放确认物理合格、但完成时间越界的候选无入选资格。
