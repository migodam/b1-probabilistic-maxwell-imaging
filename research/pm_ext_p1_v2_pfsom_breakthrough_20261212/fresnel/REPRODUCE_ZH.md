# 实测 C 组重放

## 输入与封存

本组在两个独立目录运行。角度训练只用 [第一轮](../../pm_ext_p1_pfsom_20261212/fresnel/REPRODUCE_ZH.md) 生成的 4 GHz PP 分包，主训练则读取原 13 频训练包。这两套训练观测有交集。先做角度专项，其全部预测封存后再上传主包。两次不分享材料、状态或缓存。

原校准和训练在 `.artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed/`，原始实测文件在同级项目的 `raw/`。若需要从原始官方文件重建输入，可查阅 [Geffrin–Sabouroux 数据与仪器合同](../../port_maxwell_gpu_fresnel_20261207/refine/PACKETS_ZH.md)。角度分包使用 `.artifacts/pm_ext_p1_pfsom_20261212/fresnel/split/{target-01,target-03}.npz`，从原 4 GHz PP 分别截出，含训练键、训练波和待预测角度键。线上从未接收原始测量文件、名义材料或任何评分器。其它配对条件见 [冻结约定](FREEZE_ZH.md)。

在仓库根目录设置相对路径。已有封存目录时保留原件，复跑使用单独工作树。打包程序按白名单写入，每个压缩包记录所含脚本和输入文件名。每次打包需使用新的文件名。

```bash
V=research/pm_ext_p1_v2_pfsom_breakthrough_20261212/fresnel
Z=.artifacts/pm_ext_p1_v2_pfsom_breakthrough_20261212/fresnel
python3 -B "$V/bundle.py" angles "$Z/c_angles.zip"
python3 -B "$V/bundle.py" main "$Z/c_main.zip"
```

## 单 GPU 计算

需要 Python、NumPy、SciPy 和与 GPU 匹配的 CuPy。先把角度压缩包单独上传到空工作目录，解压后执行。这里的解算器和核脚本来自 `research/port_maxwell_gpu_fresnel_20261207/refine/`，打包时会复制原文件。

```bash
python3 -m zipfile -e c_angles.zip .
python3 -B remote.py c_angles_result.zip
```

等待终端打印 `Complete` 并检查返回包中的 `angles/complete.json`。随后在另一个空目录上传主包和本目录的 [resume_main.py](resume_main.py)，两者放在一起。

```bash
python3 -m zipfile -e c_main.zip .
python3 -B resume_main.py c_main_result.zip
```

主包最初以 `remote.py` 直接运行。第一件两条 24³ 和 48³ 复波都已写出后，附加的 4³ 合成小测试把交织的多频观测前 73 行当成同一频率，触发单频算子检查。包装器仅让该单元测试先取训练首频再取 73 行。保留首件全部原始收据和返回值，按原顺序继续第二件。自检后的完整 216 维评分参考仍用每件全部合法训练频率。包装器不参与任何拟合或留出预测。主包的 `complete.json` 只记录重启后这一段的进程秒数，论文中每臂的实际耗时取各自独立训练与读出收据。

程序在每个方法完成训练或读出后更新返回包，文件出现仅代表有部分进展。完整运行以当前协议的 `complete.json` 为准。中断时保留原远端目录、设备与源码，在原目录重复相应命令会跳过已有单项收据。单臂训练中断时只重启该臂。请勿混合新旧版本收据。每件两臂在同一 GPU 串行运行，按约定更换先后顺序。

- `shared.json` 存 12³ 原训练过程和时间，`initial.npz` 存插值到 24³ 的两臂共用材料。整体主计时含合法训练包装载、前缀装配、独立细网装配及所有物理复核。所有迭代按原方程的实际接受点保存。
- 各臂 `fit.json` 含物理残差、调用账本、接纳时刻、未完成试探和停止原因。配套 `training.npz` 为最终材料与已审计训练波，`path.npz` 为各接纳材料。root 的 `profile.npz` 是冻结的 216 维 DCT 切线 Gram、先验谱、门值与经验尺度。若没有可通过审计的初值，收据保留原因，采用解析空气。
- `prediction24.npz`、`prediction48.npz` 分别含五列物理键及各键对应复数。实际原状态残差与用时见 `readout24.json`、`readout48.json`。24³ 读出也新建状态与缓存，48³ 仅复核主合同三频 TP。
- 每件预测封存后计算的 `score_only.npz` 仅含原接收 Gram、角度键、空气材料切线在 6³ 正交常数块上的 Gram 及其算子核验值。这是固定设备几何下的评分参照，不含标签，也不参与训练。另以 4³ 网格作独立小算例，核对投影、补偿、DCT 方差、门值与先验梯度，见 `test.json`。

## 离线评分与图表

将两个返回包解压到上面的 Z 目录中，保留 `angles/` 和 `main/` 的相对结构。以下命令使用 NumPy、SciPy、Matplotlib，在完整封存件上执行，不再求解三维波场。已有完整证据包可跳过 GPU 步骤。

```bash
export PATH="$PWD/Gaussian/.venv_nn/bin:$PATH"
V=research/pm_ext_p1_v2_pfsom_breakthrough_20261212/fresnel
Z=.artifacts/pm_ext_p1_v2_pfsom_breakthrough_20261212/fresnel
python3 -m zipfile -e "$Z/c_angles_result.zip" "$Z"
python3 -m zipfile -e "$Z/c_main_result.zip" "$Z"
python3 -B "$V/score.py"
python3 -B "$V/gate_audit.py"
python3 -B "$V/tables.py"
python3 -B "$V/figures.py"
```

[评分器](score.py) 先核验所有方法、实物与协议的完整性、逐臂共同初值、最终候选与路径数组的一致性、盒约束和接纳时钟，再读发布者的实测复数及名义摆位。留出波按频率、发射方位、发射极角、接收方位和极化五列物理键逐条对齐。材料评分和组别沿用 [母轮三维脚本](../../port_maxwell_full_audit_remediation_20261211/d_fresnel_audit.py)。[门值核对](gate_audit.py) 独立计算能量上限及目标闭合。所有 CSV 和运行清单位于 `evidence/`，SVG、矢量 PDF、PNG 位于 `figures/`。每个实际运行时限按墙钟执行。设备、温度和运行环境会影响截止前完成的物理复核次数，已封存件是原始配对结果的依据。
