# 重放 TM／TE 形状与表示基实验

[中文报告](index.html) · [研究交接](handoff.html) · [完整冻结输出与代码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/base-polarization-20261202)

在独立目录解压。研究源码在 `study/`，已冻结实测尺寸的合成数组在 `run/`。主结果由 Python 3.13、双精度复数和单 BLAS 线程生成。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r study/requirements.txt
PYTHON_BIN="$PWD/.venv/bin/python" bash study/reproduce.sh "$PWD/reproduced_run"
```

保持相同的种子与软件版本重放。跨机器的计时、最后几位浮点数和按 CPU 截止所得的候选可能变化，冻结数组保留本次实测候选。复用相同输出目录可按存在的完整阶段回执恢复。修改物理设计后用新的输出目录。

| 文件或目录 | 内容 |
| --- | --- |
| `run/obs/` | 10 份合法拟合端口。文件名是完整观测 ID。训练收发、噪声比例和材料范围同文件保存 |
| `run/offline/` | 两细网的干净复信号、实际噪声、三种留出及全部位置 |
| `run/fields/` | 109 点每波长、全部 18 源的复 Ez 或 Hz 和坐标。用 `fine.sample_fields` 重建 E、D |
| `run/preflight/` | 盒约束投影、三类误差复向量、材料与接收算子奇异值、绘图和真实界面复场 |
| `run/online/` | 每个求解控制的合格材料和复场轨迹、终点、计时和辅助状态 |
| `run/scored/` | 原端口训练和留出复算、同噪声与干净复场重启、独立细网重放及误差分解 |
| `run/review/` | 共同材料点的粗／细全波谱，独立界面重放、校准和隔离控制 |
| `run/subcell/` | 附加分片线性轮廓的离线占比、法向和两网全波端口 |
| `study/*audit*.py`、`study/verify_coarse.py` | 解析圆柱、连续几何积分、伴随、Jacobian 和原物理控制入口 |

矩阵轴均为接收 × 发射。材料向量按 `(y,x)` 展平。TE 场坐标为 `(E_x,E_y)` 或 `(D_x,D_y)`，共享面状态顺序为 `x 左、x 右、y 下、y 上`。长度以真空波长计，所有 D 数值已除真空介电率。报告中的“第 2 源”使用索引 2。现场的复数留出由 `port_sets` 定义。

仅检查原数据时，直接打开 `run/preflight_matrix.csv`、`run/inverse_metrics.csv`、`run/attribution.csv` 和 `run/interface_metrics.csv`。用任意支持 NPZ 的 Python 读取其引用数组。不需要重做计算来检查这些数字。

其余独立审计的命令见 [Astra 复核](REVIEW_ASTRA_ZH.md)。`run/shape_metrics.csv` 保存真实腔区、细缝两边和四个小体中心的几何核对。正式网页读取下载包内对应的 CSV。

包内含单例二阶精修及独立端口重放的首次回执。用下列命令可重建这部分离线补充结果。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python study/audit_ellipse_basin.py reproduced_run
python study/audit_ellipse_basin.py reproduced_run --continue-saved
python study/replay_restarts.py reproduced_run
python study/replay_restarts.py reproduced_run --exact-ellipse
```
