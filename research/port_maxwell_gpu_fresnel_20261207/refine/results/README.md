# Fresnel 3D 的 5 组未见复波与体积

复波误差越低越好。统计单位是三个真实物体。图示、体积 IoU 与材料误差相对发表资料的名义几何。总时间包括训练、拒绝的试探和封存波形重解。MVP 按一次三分量卷积所处理的列数计，双精度原残差列也计入。

## 官方漂移校正

| 目标 | 方法 | PP 训练 | 13 频 TP | 5.25 PP | 5.25 TP | 带外 PP | 带外 TP | 材料误差 | 名义 IoU | 总秒数 | 总 MVP | 三切面 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TwoCubes | DBIM–LM 互易回收 | 39.2% | 80.3% | 30.6% | 79.5% | 52.8% | 79.6% | 57.6% | 0.592 | 245.4 | 228,299 | [图](iop_processed_target-01_dbim.png) |
| TwoCubes | 3D FFT-CIE-I | 89.9% | 99.8% | 89.0% | 99.5% | 92.5% | 99.8% | 95.5% | 0.000 | 272.9 | 296,132 | [图](iop_processed_target-01_cie.png) |
| TwoCubes | Chaumet–Belkebir CG | 51.7% | 90.3% | 44.1% | 88.2% | 63.8% | 90.7% | 72.1% | 0.057 | 267.7 | 232,864 | [图](iop_processed_target-01_chaumet.png) |
| Cylinder | DBIM–LM 互易回收 | 93.0% | 99.7% | 91.7% | 98.8% | 98.3% | 102.9% | 97.0% | 0.014 | 241.1 | 237,326 | [图](iop_processed_target-02_dbim.png) |
| Cylinder | 3D FFT-CIE-I | 100.0% | 100.0% | 99.3% | 100.0% | 100.5% | 100.2% | 99.7% | 0.000 | 271.7 | 289,618 | [图](iop_processed_target-02_cie.png) |
| Cylinder | Chaumet–Belkebir CG | 94.8% | 100.0% | 91.2% | 99.4% | 101.7% | 102.1% | 97.5% | 0.000 | 264.8 | 260,508 | [图](iop_processed_target-02_chaumet.png) |
| CubeSpheres | DBIM–LM 互易回收 | 36.1% | 71.1% | 32.2% | 70.6% | 48.1% | 81.6% | 69.6% | 0.243 | 251.8 | 240,547 | [图](iop_processed_target-03_dbim.png) |
| CubeSpheres | 3D FFT-CIE-I | 89.6% | 99.5% | 88.8% | 100.0% | 93.8% | 100.1% | 93.9% | 0.000 | 273.9 | 290,154 | [图](iop_processed_target-03_cie.png) |
| CubeSpheres | Chaumet–Belkebir CG | 38.7% | 74.8% | 35.0% | 74.0% | 50.3% | 84.7% | 70.6% | 0.207 | 269.3 | 226,078 | [图](iop_processed_target-03_chaumet.png) |
| Cylinder | DBIM–LM 直接端口 | 89.9% | 99.9% | 94.0% | 99.0% | 90.7% | 104.2% | 98.3% | 0.086 | 267.4 | 473,076 | [图](iop_processed_target-02_dbim_plain.png) |
| TwoCubes | 低频粗网 → DBIM–LM | 22.6% | 58.9% | 17.9% | 64.3% | 34.2% | 54.6% | 39.5% | 0.715 | 220.7 | 698,562 | [图](iop_processed_target-01_dbim_continuation.png) |
| Cylinder | 低频粗网 → DBIM–LM | 89.8% | 99.9% | 93.6% | 99.2% | 91.1% | 104.1% | 97.9% | 0.080 | 225.7 | 520,179 | [图](iop_processed_target-02_dbim_continuation.png) |
| CubeSpheres | 低频粗网 → DBIM–LM | 11.6% | 48.9% | 10.4% | 52.4% | 17.7% | 54.2% | 62.0% | 0.413 | 220.7 | 713,187 | [图](iop_processed_target-03_dbim_continuation.png) |

### 带外 TP 的逐频结果

| 目标 | 方法 | 7.50 GHz | 7.75 GHz | 8.00 GHz | 带外绝对复 RMS |
|---|---|---:|---:|---:|---:|
| TwoCubes | DBIM–LM 互易回收 | 78.8% | 80.9% | 79.0% | 0.001965 |
| TwoCubes | 3D FFT-CIE-I | 99.8% | 99.9% | 99.8% | 0.002464 |
| TwoCubes | Chaumet–Belkebir CG | 90.3% | 91.3% | 90.5% | 0.002239 |
| Cylinder | DBIM–LM 互易回收 | 102.0% | 102.9% | 103.9% | 0.005481 |
| Cylinder | 3D FFT-CIE-I | 100.1% | 100.2% | 100.2% | 0.005336 |
| Cylinder | Chaumet–Belkebir CG | 101.7% | 102.1% | 102.6% | 0.005439 |
| CubeSpheres | DBIM–LM 互易回收 | 78.1% | 80.7% | 85.4% | 0.001982 |
| CubeSpheres | 3D FFT-CIE-I | 99.5% | 100.0% | 100.8% | 0.002432 |
| CubeSpheres | Chaumet–Belkebir CG | 81.3% | 83.6% | 88.5% | 0.002056 |
| Cylinder | DBIM–LM 直接端口 | 102.9% | 104.0% | 105.7% | 0.00555 |
| TwoCubes | 低频粗网 → DBIM–LM | 54.3% | 55.9% | 53.3% | 0.001346 |
| Cylinder | 低频粗网 → DBIM–LM | 102.7% | 103.9% | 105.6% | 0.005543 |
| CubeSpheres | 低频粗网 → DBIM–LM | 50.9% | 52.6% | 58.4% | 0.001315 |

## 原始总场减空场

| 目标 | 方法 | PP 训练 | 13 频 TP | 5.25 PP | 5.25 TP | 带外 PP | 带外 TP | 材料误差 | 名义 IoU | 总秒数 | 总 MVP | 三切面 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| TwoCubes | DBIM–LM 互易回收 | 35.8% | 80.3% | 29.4% | 80.1% | 46.5% | 78.9% | 55.9% | 0.614 | 313.7 | 276,654 | [图](raw_difference_target-01_dbim.png) |
| TwoCubes | 3D FFT-CIE-I | 88.4% | 99.8% | 88.4% | 99.4% | 89.6% | 99.9% | 95.0% | 0.000 | 273.2 | 295,688 | [图](raw_difference_target-01_cie.png) |
| TwoCubes | Chaumet–Belkebir CG | 47.3% | 89.6% | 41.7% | 87.9% | 57.0% | 89.9% | 70.2% | 0.123 | 272.9 | 237,690 | [图](raw_difference_target-01_chaumet.png) |
| Cylinder | DBIM–LM 互易回收 | 95.4% | 99.6% | 88.7% | 98.2% | 97.0% | 105.1% | 96.9% | 0.057 | 226.7 | 216,574 | [图](raw_difference_target-02_dbim.png) |
| Cylinder | 3D FFT-CIE-I | 100.0% | 100.0% | 99.3% | 100.0% | 100.4% | 100.2% | 99.6% | 0.000 | 270.5 | 291,486 | [图](raw_difference_target-02_cie.png) |
| Cylinder | Chaumet–Belkebir CG | 96.2% | 100.0% | 90.5% | 99.7% | 101.7% | 101.8% | 98.0% | 0.000 | 228.1 | 229,186 | [图](raw_difference_target-02_chaumet.png) |
| CubeSpheres | DBIM–LM 互易回收 | 17.8% | 51.1% | 14.6% | 53.5% | 33.6% | 59.4% | 61.3% | 0.387 | 224.8 | 207,137 | [图](raw_difference_target-03_dbim.png) |
| CubeSpheres | 3D FFT-CIE-I | 88.1% | 99.3% | 88.5% | 100.0% | 92.3% | 99.8% | 93.6% | 0.000 | 271.8 | 289,198 | [图](raw_difference_target-03_cie.png) |
| CubeSpheres | Chaumet–Belkebir CG | 30.7% | 69.6% | 30.5% | 70.4% | 43.7% | 79.6% | 68.2% | 0.289 | 266.6 | 205,896 | [图](raw_difference_target-03_chaumet.png) |

### 带外 TP 的逐频结果

| 目标 | 方法 | 7.50 GHz | 7.75 GHz | 8.00 GHz | 带外绝对复 RMS |
|---|---|---:|---:|---:|---:|
| TwoCubes | DBIM–LM 互易回收 | 78.0% | 79.7% | 78.9% | 0.002418 |
| TwoCubes | 3D FFT-CIE-I | 100.0% | 99.9% | 100.0% | 0.003062 |
| TwoCubes | Chaumet–Belkebir CG | 89.5% | 90.2% | 89.9% | 0.002755 |
| Cylinder | DBIM–LM 互易回收 | 104.4% | 105.3% | 106.1% | 0.006795 |
| Cylinder | 3D FFT-CIE-I | 100.1% | 100.2% | 100.2% | 0.006474 |
| Cylinder | Chaumet–Belkebir CG | 101.6% | 101.8% | 102.0% | 0.006576 |
| CubeSpheres | DBIM–LM 互易回收 | 56.3% | 58.8% | 64.2% | 0.001757 |
| CubeSpheres | 3D FFT-CIE-I | 99.2% | 99.7% | 100.6% | 0.002949 |
| CubeSpheres | Chaumet–Belkebir CG | 76.5% | 79.0% | 84.2% | 0.002351 |

## 同一材料在两种正演网格上的带外 TP

把每个材料体素原样展开成八个细体素后，用同一标定重新计算复波。墙钟为细网格的额外正演时间。

| 目标 | 方法 | 24³ 三频合计 | 48³ 三频合计 | 48³ 7.50 GHz | 48³ 7.75 GHz | 48³ 8.00 GHz | 额外秒数 |
|---|---|---:|---:|---:|---:|---:|---:|
| TwoCubes | DBIM–LM 互易回收 | 79.6% | 79.0% | 78.3% | 80.3% | 78.2% | 19.7 |
| TwoCubes | 3D FFT-CIE-I | 99.8% | 99.8% | 99.8% | 99.9% | 99.8% | 20.1 |
| TwoCubes | Chaumet–Belkebir CG | 90.7% | 90.5% | 90.1% | 91.1% | 90.2% | 17.6 |
| Cylinder | DBIM–LM 互易回收 | 102.9% | 102.9% | 101.9% | 102.8% | 103.8% | 17.4 |
| Cylinder | 3D FFT-CIE-I | 100.2% | 100.2% | 100.1% | 100.2% | 100.2% | 18.0 |
| Cylinder | Chaumet–Belkebir CG | 102.1% | 102.1% | 101.7% | 102.1% | 102.6% | 18.0 |
| CubeSpheres | DBIM–LM 互易回收 | 81.6% | 81.0% | 77.6% | 80.2% | 84.7% | 18.4 |
| CubeSpheres | 3D FFT-CIE-I | 100.1% | 100.1% | 99.4% | 100.0% | 100.8% | 17.4 |
| CubeSpheres | Chaumet–Belkebir CG | 84.7% | 84.0% | 80.8% | 82.9% | 87.7% | 18.4 |
| TwoCubes | 低频粗网 → DBIM–LM | 54.6% | 55.7% | 55.3% | 56.6% | 55.2% | 25.4 |
| Cylinder | 低频粗网 → DBIM–LM | 104.1% | 104.3% | 102.8% | 104.2% | 106.0% | 25.4 |
| CubeSpheres | 低频粗网 → DBIM–LM | 54.2% | 53.0% | 50.1% | 51.6% | 56.7% | 25.9 |

[逐组与逐频原始分数](scorecard.json) · [复波、材料与时间的冻结口径](../FREEZE_ZH.md)
