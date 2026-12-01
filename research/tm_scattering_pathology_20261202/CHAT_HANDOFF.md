# 六件 TM 逆散射标本的研究交接

本轮研究已完成 6 件材料、12 套单频观测和 72 次在线运行。五个非线性方向含两种 CIE 设置，各保留 1、10、50、200 步。BP 保留一步。使用独立方脉冲 96² 造数、圆盘脉冲 32² 反演和名义 10% 的 proper 复高斯噪声。 [中文报告](REPORT_ZH.md) · [重跑命令](REPRODUCE.md)

## 重新进入时先看

- 闭壳满环的数据能够检出删弱核的有限改动。真空在 32² 原频目标的 1024 个非负方向上均有正偏导。FFT-TSOM 用辅助电流的端口误差 2.78%，同一材料真重解 100.12%，是一条直接的读出断裂见证。 [原频 Jacobian](results/vacuum.csv) · [同步检查点](results/checkpoints.csv)
- 弱体的能量比可达约 10⁻³，弱区原频梯度仍会超过强区。闭壳满环 Hard、Soft 首次抹平在 9、15 步，末步均重新显出，半环始终没有过出现门槛。 [分区梯度](results/gradients.csv) · [逐步材料](results/weak_steps.csv)
- 闭壳核的亚粗格排列在两个孔径都近随机猜测，已知核有无则清晰可辨。CIE 的末档剖面减少了若干强散射射线的极小数，在双弱半环却新增通往失败终点的弦上极小。 [已知材料对](results/detectability.csv) · [原频/CIE 极值](results/slices/extrema.csv)

研究归因的单位是同一个对象及其明确指定的材料改动。六个主特征的二选一高功效针对已知材料对。离线 C 腔扫频及剖面内层最小二乘只用于诊断。继续引用时同时带上具体孔径、噪声口径、反演网格和原频真重解结果。 [冻结合同](FROZEN_DESIGN.md) · [代码与数组 Release](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tm-scattering-pathology-20261202)
