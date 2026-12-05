# 跨极化负载的单端口判别交接

2026-12-06 · Inv_SLAM

固定混合桥能将镜像奇互导纳转到单端口反射。未知但同次恒定的标量馈路将整个单桥扫描与材料符号混淆。三次可达端接地与一次混合桥恢复相对坐标的射影可辨识性。实际留出了另一个桥相位和不同的隐藏终端。用相同桥模仿材料的无源漏导反例在固定隐藏终端下成立，改变该终端使其出现偏差。 [论文主张](index.html) · [算子与适用条件](index.html#operator)

二维保留有限孔径、只删内部纵向项、E／D 换元和独立圆盘零符号。原尺寸椭圆的纵向反馈抑制奇响应，固定中心与孔径缩到原尺度的 32% 后，删项将单位面积奇响应降至完整状态的约 29%。三维用新单平面 PEC 阵列，留出的隐藏接地由原电流与端口联合方程解出。原粗网网格差与删反馈方向相反，进一步加密后，锚定原波的删项误差已达网格差的 4.74–4.78 倍。 [二维](index.html#te) · [三维](index.html#vector)

当前结论的最小可复现入口如下，输出到本研究的 evidence 目录。两个新全波数据族及观测 ID 已登记在实验手册。只有重复噪声与开关状态变体，并入同一物体计数。中间和末端复波、正负分支、本征端口与字段都附在数据包。

    Gaussian/.venv_nn/bin/python research/port_maxwell_loaded_parity_20261206/run.py

独立正演可从同一项目根按下列入口恢复。默认二维与三维输出写入相应任务目录。试验中的粗细网、饱和损耗和归一化见 JSON。

    python3 research/port_maxwell_loaded_parity_20261206/te_ports.py
    python3 research/port_maxwell_loaded_parity_20261206/te_ports.py --shrink-only --spectral-n 180 --fine-n 220
    python3 research/port_maxwell_loaded_parity_20261206/vector_ports.py
    python3 research/port_maxwell_loaded_parity_20261206/vector_ports.py --hidden-holdout
    python3 research/port_maxwell_loaded_parity_20261206/vector_ports.py --pec-near-refined

板级验证需要将隐藏终端留在板面，独立测量混合桥的对地漏导，并验证四次测量期间馈路达到同次共同条件。绝对背景阻抗和任意多端口漂移仍使用原统一参考面及五态框架。 [完整数据与源码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-loaded-parity-20261206)
