# 守恒二维采集与盲波复算入口

所有长度以中心频率空气波长计。进入本目录后在 CPU 单线程运行。原始运行环境为 macOS arm64、Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1。绘图和弧段读取另需 Matplotlib 与 contourpy。在线隔离入口使用 macOS 的 sandbox-exec，读取既有封存候选的离线评分不依赖它。

## 从既有封存结果复算

以下入口只重解及核对既有候选。评分已存在时直接跳过。两个早期预算是同一求解的墙钟前缀。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=../../../Gaussian/.venv_nn/bin/python
"$PY" dispatch.py score --workers 2 --grid 180 240 --budget 180
"$PY" dispatch.py score --workers 2 --grid 180 240 --budget 30 90
"$PY" native_holdout.py --merge priority_refined remaining_refined --tag all_refined
"$PY" figures.py
"$PY" verify_scores.py
```

自模型 H2 两批原始谱网格结果可分别用下列命令补算。

```sh
"$PY" native_holdout.py --case TEWB01 TEWB02 TEWB04 TEWB05 TEWB07 TEWB08 --grid 120 180 --tag priority_refined
"$PY" native_holdout.py --case TEWB03 TEWB06 TEWB09 --grid 120 180 --tag remaining_refined
```

## 从装置和 CAD 再生成

下列命令按数据流顺序运行，盘上已有的原生参考只读复用。请保留封存系数和对应费用。任一重新反演的墙钟前缀受当时机器负载影响。

```sh
"$PY" acquire.py --grid 80 120 180 240 320
"$PY" acquire.py --grid 120 180 240 320 --tm4
"$PY" acquire.py --grid 80 120 180 240 320 --freeze --tm4 120 180 240 320
"$PY" audit.py te 120 320
"$PY" audit.py te 180 320
"$PY" audit.py te 240 320
"$PY" audit.py te 120 320 --mixed --full-only
"$PY" audit.py te 180 320 --mixed --full-only
"$PY" audit.py tm 120 320
"$PY" audit.py tm 180 320
"$PY" audit.py tm 240 320
"$PY" audit.py summary 240 180 --tm-fvm 320 --te-mix 180 120
"$PY" qualifications.py
"$PY" invert.py --case TEWB01 --check-jacobian
"$PY" dispatch.py invert --workers 3
```

## 数据位置与键名

- `reference/` 保存独立 \(H_z\) 或 \(E_z\) 方程求得的原生复端口阻抗、代数残差、互易误差和耗时。冻结步骤经已知加载组装成固定参考面的原波。物体、物理极化、频率、数组路径及生成记录在 [观察号表](observation_ids.csv)。
- `legal/` 是在线输入，只含三频拟合块、仪器参考和可独立测量的空腔阻抗。在线工作进程读取隔离，禁止访问 `scoring/`、`reference/`、`parity/`、`offline/`、`results/` 和生成几何的 Python 代码。
- `sealed/` 存完整连续基系数。JSON 给出实墙钟、CPU、前向次数、每次线搜索和停机原因。第三个索引对应名义 180 秒的最后已完成解。
- `scoring/` 保留 H1/H2 目标复波、独立干净波和原生网格阶梯。`results/` 保留共同 \(H_z\)、\(E_z\) 两网格重解、同色标材料面板、真值和界面复数数组。文件名为 `TEWBnn_<arm>_<seconds>.npz`，伴随 JSON 放逐频块误差与耗时。
- [复波证据包](wave_evidence.npz) 中，例如 `TEWB01/te/180/grid240_te/f1.18_h2_cross` 是完整 TE 的共同守恒 \(H_z\) 预测，`TEWB01/te/held_observed/f1.18_h2_cross` 是对应含噪原波。同名加 `clean_` 为独立无噪参考。训练预测使用 `{物体}/{臂}/{秒}/train_predicted/{波组}`，训练观测使用 `{物体}/{原生极化}/train_observed/{波组}`。自模型 H2 预测位于 `{物体}/{臂}/180/own_n180/h2_cross`。NumPy 的 `np.load` 可按这些键读取。
- 材料误差在 397×397 物理采样面上评估。界面读数沿真 CAD 轮廓，按固定物理偏移 \(0.008\lambda_0\) 从两侧采错位通量。用弧长积分结合坐标和模态提取 \(D_n\) 与束缚电荷。
