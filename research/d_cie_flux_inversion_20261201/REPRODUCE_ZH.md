# 完整复现

[报告](REPORT_ZH.md) · [理论推导](THEORY_ZH.md) · [研究交接](HANDOFF_ZH.md) · [冻结数组和线上轨迹下载](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/d-cie-flux-inversion-20261201)

## 从已保存端点复算

下载 Release 的实验包，解压到一个独立目录。里面的 `data/train` 是盲输入。材料参考和未见源复场在 `data/offline`。预测、原频审计和付费轨迹在 `results/online` 与 `results/grid36`。评分程序用独立的空间核矩阵组装重解原频 Maxwell，再计算留出场和材料误差。机器产生的原始墙钟保存于回执，离线复算不改在线候选。

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
D_CIE_PYTHON="$PWD/.venv/bin/python" bash run_reproduction.sh verify-saved
```

- [采集、已知解析解及守恒检查](DESIGN_FORWARD_ZH.md)
- [在线算法、原频选点与方法适配](METHODS_ZH.md)
- [实验参数和评判规则](DESIGN_ZH.md)
- [96 个观测 ID、合法字段和复现登记](registry/OBSERVATIONS.csv)

## 从源码生成

在没有 `data` 和 `results/online` 的新目录中使用下列入口。在多核机器上可用 `D_CIE_JOBS` 调整并发。各数值进程把 BLAS 线程固定为 1。18 s 与 75 s 是实际端到端墙钟门槛，另一主机或不同负载可能改变完成的审计前缀。冻结端点的指标复算用上一个入口。

```bash
D_CIE_PYTHON="$PWD/.venv/bin/python" D_CIE_JOBS=4 bash run_reproduction.sh regenerate
```

完整队列从解析圆柱检查、113/89 点每波长守恒正演与 96 个带噪视图生成开始。在线反演读取 `data/train`。随后执行盲端点复算、同色标图、二维和三维制造面通量算例、已知壁填腔响应和 36² 网格灵敏度。所有仿真用无损相对介电常数与真空波长单位，介电盒为 [1,8]。三维制造测试只检查开放域离散算子。

独立复核的入口及其参数见[评分审查](REVIEW_INDEPENDENT_ZH.md)和[两种传播器的留出复算](REVIEW_FORWARD_ZH.md)。

## 公共输入和主要输出

| 文件或目录 | 内容 |
|---|---|
| `data/train/<ID>.npz` | 带噪拟合复场、源角度、接收极化、位置、材料盒、原频和网格 |
| `data/offline/<物体 ID>.npz` | 独立清洁复场、实际噪声抽样、粗网参考材料和空腔掩码 |
| `data/field_reference/` | 两个交错电场分量，可通过生产采集脚本重建 |
| `results/online/<ID>/<方法>/<初值>/` | 逐次迭代费用、原频审计结束时间、候选材料与训练复场 |
| `results/evaluation/metrics.csv` | 逐视图、逐方法、逐预算材料和物理复场指标 |
| `results/evaluation/object_pairs.csv` | 每个物体先跨配对条件平均的效果量 |
| `results/evaluation/paired_summary.json` | 物体重抽样、两孔径和逐噪声区间 |
| `results/grid36_evaluation/` | 相同读数的 36² 复算 |
| `figures/maps/` | 16 件材料的六条件同色标图 |
