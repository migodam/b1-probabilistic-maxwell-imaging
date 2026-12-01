# FFT-TSOM 引擎合同

检验的物理主张是临时将内部传播从 $G_{k_0}$ 改成 $G_{k_0+i\alpha}$，恢复无损后仍能走到经原方程审计更好的材料点。调用方在独立开发集冻结剂量。生产反演接收 $\alpha_0$，三个阶段分别用 $(\alpha_0,\alpha_0/4,0)$。两条无损对照始终用档案原核。

## 更新与控制

- 直接调用上一轮的 `CurrentSpace`、`current_step`、`material_update`、`TorchGreen`、`TorchPhysicalAudit` 和可选 `StageGraph`。同一观测的四个主臂使用公开 `m_init`、实材料盒和实际训练端口掩码。按网格、电尺寸及公开实测配置使用档案日程。同名 Austria 条件中的对比度标签不进入共同日程。所有臂在每个阶段重置 PR 记忆。
- Hard 的 `CurrentSpace` 用原生系数 $\gamma$ 生成 $J=J_d+(I-VV^H)F^{-1}_{m_f}\gamma$。Soft 保留同一个 $\gamma$ 块，加上每源同一谱基的 $V\eta$ 项，初始 $\eta=0$。源掩码异构时，各源只在自己的有效谱系数上更新。两臂都在原系数上逐源执行 PR+ 和线步。固定 $\eta=0$ 时 Soft 的暗空间作用与伴随等于 Hard。旧全局 PR、正交坐标版 Soft 用于数值迁移核对。
- 当前 $\beta$ 在四个 CIE 臂全程固定为首阶段取值，材料 $\beta$ 逐阶段退火。共同 NIE 两个 $\beta$ 按同一组节点同步变化。文献 $\beta$ 列对论文已有具名试验读取论文对应 $\beta$，其余使用原论文公开参考 $(6,2,0.5)$。两列均保留共同的实盒、初值、傅里叶带宽、弱平滑和 TV 及原频选点。卷积复波数替换覆盖所有滞后和解析圆盘自项，入射场、接收场、原频材料含义均从同一个公开观测保留。
- 停机量为 $\delta_\gamma=\sqrt{\operatorname{mean}_s\|\Delta\gamma_s\|^2/\|\gamma_{s,old}\|^2}$，以旧系数归一。$\eta$ 有独立同形统计。分子、分母均零的源记零。只有分母为零时记 $+\infty$。每阶段自第二步记首次通过共同门和原论文门的步数。共同 CIE 门为 .001，原生 NIE 首阶段为 .01、后两阶段为 .001。完整日程只记录触发，总共 900 步。

## 付费候选

起点、每 50 步及每阶段末审计原方程 $(I-\chi G_{k_0})J=\chi B$。所有源逐一通过原状态残差门后，以训练端口全波残差和同一弱材料先验的目标选点。首次目标严格降低才替换已选材料。审计失败和墙钟截止后完成的候选保留在序列中。共同墙钟前缀用 `elapsed_wall_s` 过滤后，以同一规则重放选点，包括步 0。

外层墙钟从建立各臂上下文前开始，到最后读回结束。观测读入由主调度另计。账本含 CPU、CUDA 事件间隔与显存峰值，以及变换、分解、右端项和 FP64 回退等调用计数。CUDA 事件覆盖两端间隔，其中包括主机安排造成的空档。

`candidate_chi`、`candidate_step`、`candidate_wall_s` 可与回执逐行关联。保留逐源物理状态残差以及掩码内的原频预测数据。三个辅助残差分别为训练口相对 Frobenius 数据残差、工作频率内部相对残差、原频内部相对残差。后两项以逐源入射场能量归一后取均值开方。以 `Budget(save_auxiliary_state=True)` 重放时保存每个非初始审计点的辅助电流和电场。生产轨迹同时以独立文件保存完整物理电流，可在 FFT-TSOM 引擎外逐候选复算原方程。开发复算选定的归档原频直接路径及比较耗时见冻结回执。

## 调用与核验

从本轮目录调用 `engine.va_cie.run_timed(case, arm, alpha0=..., budget=...)`。返回选中材料、结构化回执、轨迹数组。臂名为 `hard_cie`、`vl_hard_cie`、`soft_cie`、`vl_soft_cie`、`nie_common`、`nie_native`。

`python -B -m engine.verify_engine` 用合成数值探针及只含公开输入的历史文件，核对零剂量的两组逐位一致、Soft 冻结可见系数后回到 Hard、原无损 Hard 与历史全局 Soft 回放、复波数核解析自项的独立积分，以及全部数值探针候选的原频稠密复算。已执行的 CPU FP64 数值见 [CPU_VERIFICATION.json](CPU_VERIFICATION.json)。可在 CUDA 主机加 `--device cuda --skip-online-archive` 重放数值探针。
