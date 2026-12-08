# 校准误差、无源性与局部信息

除无源性栏外，每件材料先在采集频率上取中位数，再在物体间取中位数。无源性栏给出估计的新加载功率波曾出现最大奇异值大于一的独立材料数。模型波的端口、时间和噪声定义见各组来源。

Schur 损失指实部和虚部的等精度局部方向中，消去不确定仪器后保留的信息迹所减少的比例。最大噪声倍数是原波标准差的最大放大因子。逐口标定的误差传播采用各自已付费的标量 SOL 观测。精确仪器对照在该项只计算扣除有噪空场的代价。

| 场景 | 标定 | 误差模型 | 母材料数 | 留出加载 RMS/σ | 裸 ΔU 误差 (%) | 波奇异值 >1 | Schur 损失 | RMS 噪声倍数 | 最大噪声倍数 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| TE R1 | Known RF network, equal VNA time | Coupled calibration chart | 6 | 0.162 | 5.5 | 0 | — | — | — |
| TE R1 | Stale offline SOLT | Coupled calibration chart | 6 | 0.162 | 5.5 | 0 | — | — | — |
| TE R1 | Per-port refresh | Coupled calibration chart | 6 | 0.418 | 12.5 | 0 | — | — | — |
| TE R1 | Seven-state shared-map plug-in | Coupled calibration chart | 6 | 0.535 | 10.5 | 0 | 0.5 | 1.42 | 1.43 |
| TE R1 | Native 5+1 fixed GLS | Coupled calibration chart | 6 | 0.494 | 9.66 | 0 | 0.5 | 1.42 | 1.43 |
| TE R1 | Resistive 4+1, 0.5% load tolerance | Coupled calibration chart | 6 | 14.7 | 43 | 0 | 0.539 | 1.52 | 2.54 |
| TE R1 | Resistive 4+1, 1% load tolerance | Coupled calibration chart | 6 | 16.4 | 56 | 0 | 0.539 | 1.52 | 2.72 |
| TE R1 | Upstream series | Coupled calibration chart | 6 | 0.651 | 11.9 | 0 | 0.762 | 1.49 | 2.78 |
| TE R1 | Upstream series with fitted shunt | Coupled calibration chart | 6 | 0.613 | 11.9 | 0 | 0.762 | 1.49 | 2.78 |
| TE R1 | Deep series, no compensation | Coupled calibration chart | 6 | 0.447 | 11.5 | 0 | 0.585 | 1.29 | 1.8 |
| TE R1 | Deep series, fixed protection | Coupled calibration chart | 6 | 0.447 | 14.5 | 0 | 0.596 | 1.29 | 1.93 |
| TE R1 | Deep series, two-step compensation | Coupled calibration chart | 6 | 0.479 | 58.9 | 0 | 0.332 | 1.22 | 1.42 |
| TE R2 | Known RF network, equal VNA time | Coupled calibration chart | 6 | 0.162 | 6.52 | 0 | — | — | — |
| TE R2 | Stale offline SOLT | Coupled calibration chart | 6 | 30.7 | 23.5 | 0 | — | — | — |
| TE R2 | Per-port refresh | Coupled calibration chart | 6 | 13.8 | 27.5 | 0 | — | — | — |
| TE R2 | Seven-state shared-map plug-in | Coupled calibration chart | 6 | 0.539 | 12.4 | 0 | 0.5 | 1.42 | 1.43 |
| TE R2 | Native 5+1 fixed GLS | Coupled calibration chart | 6 | 0.498 | 11.4 | 0 | 0.5 | 1.42 | 1.43 |
| TE R2 | Resistive 4+1, 0.5% load tolerance | Coupled calibration chart | 6 | 13.6 | 50.7 | 0 | 0.54 | 1.51 | 2.56 |
| TE R2 | Resistive 4+1, 1% load tolerance | Coupled calibration chart | 6 | 15.4 | 58.6 | 0 | 0.544 | 1.53 | 2.8 |
| TE R2 | Upstream series | Coupled calibration chart | 6 | 0.654 | 14.1 | 0 | 0.763 | 1.49 | 2.77 |
| TE R2 | Upstream series with fitted shunt | Coupled calibration chart | 6 | 0.612 | 14.1 | 0 | 0.763 | 1.49 | 2.77 |
| TE R2 | Deep series, no compensation | Coupled calibration chart | 6 | 0.446 | 13.7 | 0 | 0.585 | 1.29 | 1.8 |
| TE R2 | Deep series, fixed protection | Coupled calibration chart | 6 | 0.446 | 17 | 0 | 0.596 | 1.29 | 1.94 |
| TE R2 | Deep series, two-step compensation | Coupled calibration chart | 6 | 0.477 | 69.5 | 0 | 0.332 | 1.22 | 1.42 |
| TE R3 | Known RF network, equal VNA time | Coupled calibration chart | 6 | 0.136 | 7.26 | 0 | — | — | — |
| TE R3 | Stale offline SOLT | Coupled calibration chart | 6 | 348 | 8.31e+03 | 0 | — | — | — |
| TE R3 | Per-port refresh | Coupled calibration chart | 6 | 97.1 | 2.31e+03 | 0 | — | — | — |
| TE R3 | Seven-state shared-map plug-in | Coupled calibration chart | 6 | 343 | 8.62e+03 | 0 | 0.5 | 1.42 | 1.43 |
| TE R3 | Native 5+1 fixed GLS | Coupled calibration chart | 6 | 343 | 8.62e+03 | 0 | 0.5 | 1.42 | 1.43 |
| TE R3 | Resistive 4+1, 0.5% load tolerance | Coupled calibration chart | 6 | 115 | 3.58e+03 | 0 | 0.54 | 1.51 | 2.56 |
| TE R3 | Resistive 4+1, 1% load tolerance | Coupled calibration chart | 6 | 114 | 3.68e+03 | 0 | 0.544 | 1.53 | 2.8 |
| TE R3 | Upstream series | Coupled calibration chart | 6 | 148 | 2.3e+03 | 0 | 0.756 | 1.47 | 2.66 |
| TE R3 | Upstream series with fitted shunt | Coupled calibration chart | 6 | 35.5 | 2.3e+03 | 0 | 0.756 | 1.47 | 2.66 |
| TE R3 | Deep series, no compensation | Coupled calibration chart | 6 | 0.443 | 16.7 | 0 | 0.583 | 1.28 | 1.79 |
| TE R3 | Deep series, fixed protection | Coupled calibration chart | 6 | 0.443 | 20.3 | 0 | 0.589 | 1.28 | 1.89 |
| TE R3 | Deep series, two-step compensation | Coupled calibration chart | 6 | 0.474 | 76.6 | 0 | 0.328 | 1.22 | 1.41 |
| 3D R1 | Known RF network, equal VNA time | Coupled calibration chart | 6 | 0.171 | 0.663 | 0 | — | — | — |
| 3D R1 | Stale offline SOLT | Coupled calibration chart | 6 | 0.173 | 0.662 | 0 | — | — | — |
| 3D R1 | Per-port refresh | Coupled calibration chart | 6 | 0.441 | 1.53 | 0 | — | — | — |
| 3D R1 | Seven-state shared-map plug-in | Coupled calibration chart | 6 | 0.595 | 1.28 | 0 | 0.564 | 1.49 | 1.91 |
| 3D R1 | Native 5+1 fixed GLS | Coupled calibration chart | 6 | 0.549 | 1.19 | 0 | 0.564 | 1.49 | 1.91 |
| 3D R1 | Resistive 4+1, 0.5% load tolerance | Coupled calibration chart | 6 | 12.4 | 20.2 | 0 | 0.824 | 5.59 | 26.2 |
| 3D R1 | Resistive 4+1, 1% load tolerance | Coupled calibration chart | 6 | 14.4 | 24.9 | 0 | 0.824 | 5.76 | 27.4 |
| 3D R1 | Upstream series | Coupled calibration chart | 6 | 0.681 | 4.72 | 0 | 0.822 | 1.56 | 4.25 |
| 3D R1 | Upstream series with fitted shunt | Coupled calibration chart | 6 | 0.646 | 4.72 | 0 | 0.822 | 1.56 | 4.25 |
| 3D R1 | Deep series, no compensation | Coupled calibration chart | 6 | 0.664 | 4.92 | 0 | 0.814 | 1.54 | 4.16 |
| 3D R1 | Deep series, fixed protection | Coupled calibration chart | 6 | 0.664 | 23.3 | 0 | 0.546 | 1.42 | 3.35 |
| 3D R1 | Deep series, two-step compensation | Coupled calibration chart | 6 | 0.71 | 23.8 | 0 | 0.412 | 1.31 | 3.13 |
| 3D R2 | Known RF network, equal VNA time | Coupled calibration chart | 6 | 0.17 | 0.782 | 0 | — | — | — |
| 3D R2 | Stale offline SOLT | Coupled calibration chart | 6 | 35.8 | 23.5 | 0 | — | — | — |
| 3D R2 | Per-port refresh | Coupled calibration chart | 6 | 13.2 | 20.6 | 0 | — | — | — |
| 3D R2 | Seven-state shared-map plug-in | Coupled calibration chart | 6 | 0.602 | 1.52 | 0 | 0.565 | 1.49 | 1.91 |
| 3D R2 | Native 5+1 fixed GLS | Coupled calibration chart | 6 | 0.555 | 1.41 | 0 | 0.565 | 1.49 | 1.91 |
| 3D R2 | Resistive 4+1, 0.5% load tolerance | Coupled calibration chart | 6 | 12.5 | 22.7 | 0 | 0.818 | 5.46 | 25.3 |
| 3D R2 | Resistive 4+1, 1% load tolerance | Coupled calibration chart | 6 | 15.3 | 27.3 | 0 | 0.832 | 5.67 | 27 |
| 3D R2 | Upstream series | Coupled calibration chart | 6 | 0.686 | 5.66 | 0 | 0.821 | 1.56 | 4.24 |
| 3D R2 | Upstream series with fitted shunt | Coupled calibration chart | 6 | 0.641 | 5.66 | 0 | 0.821 | 1.56 | 4.24 |
| 3D R2 | Deep series, no compensation | Coupled calibration chart | 6 | 0.668 | 5.88 | 0 | 0.813 | 1.54 | 4.14 |
| 3D R2 | Deep series, fixed protection | Coupled calibration chart | 6 | 0.668 | 16 | 0 | 0.546 | 1.42 | 3.35 |
| 3D R2 | Deep series, two-step compensation | Coupled calibration chart | 6 | 0.714 | 28.5 | 0 | 0.411 | 1.31 | 3.13 |
| 3D R3 | Known RF network, equal VNA time | Coupled calibration chart | 6 | 0.144 | 0.874 | 0 | — | — | — |
| 3D R3 | Stale offline SOLT | Coupled calibration chart | 6 | 270 | 868 | 0 | — | — | — |
| 3D R3 | Per-port refresh | Coupled calibration chart | 6 | 91.9 | 255 | 0 | — | — | — |
| 3D R3 | Seven-state shared-map plug-in | Coupled calibration chart | 6 | 275 | 878 | 0 | 0.565 | 1.49 | 1.91 |
| 3D R3 | Native 5+1 fixed GLS | Coupled calibration chart | 6 | 275 | 878 | 0 | 0.565 | 1.49 | 1.91 |
| 3D R3 | Resistive 4+1, 0.5% load tolerance | Coupled calibration chart | 6 | 122 | 519 | 0 | 0.818 | 5.46 | 25.3 |
| 3D R3 | Resistive 4+1, 1% load tolerance | Coupled calibration chart | 6 | 122 | 538 | 0 | 0.832 | 5.67 | 27 |
| 3D R3 | Upstream series | Coupled calibration chart | 6 | 50.9 | 255 | 0 | 0.816 | 1.53 | 4.07 |
| 3D R3 | Upstream series with fitted shunt | Coupled calibration chart | 6 | 12.6 | 255 | 0 | 0.816 | 1.53 | 4.07 |
| 3D R3 | Deep series, no compensation | Coupled calibration chart | 6 | 0.652 | 7.1 | 0 | 0.808 | 1.51 | 3.97 |
| 3D R3 | Deep series, fixed protection | Coupled calibration chart | 6 | 0.652 | 18.3 | 0 | 0.539 | 1.4 | 3.27 |
| 3D R3 | Deep series, two-step compensation | Coupled calibration chart | 6 | 0.697 | 33 | 0 | 0.406 | 1.3 | 3.03 |
| TE R1 | Known RF network, equal VNA time | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.5 | 1.41 | 1.42 |
| TE R1 | Stale offline SOLT | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.5 | 1.41 | 1.42 |
| TE R1 | Per-port refresh | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.535 | 1.49 | 1.86 |
| TE R2 | Known RF network, equal VNA time | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.5 | 1.41 | 1.42 |
| TE R2 | Stale offline SOLT | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.5 | 1.41 | 1.42 |
| TE R2 | Per-port refresh | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.535 | 1.49 | 1.87 |
| TE R3 | Known RF network, equal VNA time | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.402 | 1.29 | 1.32 |
| TE R3 | Stale offline SOLT | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.5 | 1.41 | 1.42 |
| TE R3 | Per-port refresh | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.501 | 1.44 | 1.8 |
| 3D R1 | Known RF network, equal VNA time | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.49 | 1.41 | 1.5 |
| 3D R1 | Stale offline SOLT | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.49 | 1.41 | 1.5 |
| 3D R1 | Per-port refresh | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.548 | 1.51 | 2.02 |
| 3D R2 | Known RF network, equal VNA time | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.49 | 1.41 | 1.5 |
| 3D R2 | Stale offline SOLT | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.493 | 1.41 | 1.49 |
| 3D R2 | Per-port refresh | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.549 | 1.51 | 2.04 |
| 3D R3 | Known RF network, equal VNA time | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.41 | 1.3 | 1.37 |
| 3D R3 | Stale offline SOLT | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.493 | 1.41 | 1.49 |
| 3D R3 | Per-port refresh | Scalar SOL uncertainty or noisy empty reference | 6 | — | — | — | 0.517 | 1.46 | 1.97 |
| TM · 350 MHz R1 | Known RF network, equal VNA time | TM RF-only board replay | 9 | 0.246 | 0.326 | 0 | 0.501 | 1.45 | 1.98 |
| TM · 350 MHz R1 | Stale offline SOLT | TM RF-only board replay | 9 | 0.248 | 0.329 | 0 | 0.501 | 1.45 | 1.98 |
| TM · 350 MHz R1 | Per-port refresh | TM RF-only board replay | 9 | 0.631 | 0.776 | 0 | 0.531 | 1.53 | 2.22 |
| TM · 350 MHz R1 | Seven-state shared-map plug-in | TM RF-only board replay | 9 | 1.27 | 1.47 | 0 | 0.752 | 3.32 | 10.1 |
| TM · 350 MHz R1 | Native 5+1 fixed GLS | TM RF-only board replay | 9 | 1.17 | 1.36 | 0 | 0.752 | 3.32 | 10.1 |
| TM · 350 MHz R1 | Resistive 4+1, 0.5% load tolerance | TM RF-only board replay | 9 | 11.7 | 24.1 | 0 | 0.917 | 82.3 | 529 |
| TM · 350 MHz R1 | Resistive 4+1, 1% load tolerance | TM RF-only board replay | 9 | 12.4 | 25.8 | 0 | 0.917 | 81.1 | 515 |
| TM · 350 MHz R1 | Upstream series | TM RF-only board replay | 9 | 8.75 | 2.93 | 0 | 0.99 | 11.7 | 43.6 |
| TM · 350 MHz R1 | Upstream series with fitted shunt | TM RF-only board replay | 9 | 8.26 | 2.93 | 0 | 0.99 | 11.7 | 43.6 |
| TM · 350 MHz R1 | Deep series, no compensation | TM RF-only board replay | 9 | 8.46 | 2.9 | 0 | 0.99 | 11.3 | 42.1 |
| TM · 350 MHz R1 | Deep series, fixed protection | TM RF-only board replay | 9 | 8.46 | 1.61 | 0 | 0.903 | 3.67 | 14.2 |
| TM · 350 MHz R1 | Deep series, two-step compensation | TM RF-only board replay | 9 | 9.05 | 1.57 | 0 | 0.769 | 2.72 | 9.16 |
| TM · 350 MHz R2 | Known RF network, equal VNA time | TM RF-only board replay | 9 | 0.243 | 0.387 | 0 | 0.501 | 1.45 | 1.97 |
| TM · 350 MHz R2 | Stale offline SOLT | TM RF-only board replay | 9 | 59.6 | 40.7 | 0 | 0.513 | 1.45 | 2.07 |
| TM · 350 MHz R2 | Per-port refresh | TM RF-only board replay | 9 | 25.4 | 29.7 | 0 | 0.531 | 1.52 | 2.2 |
| TM · 350 MHz R2 | Seven-state shared-map plug-in | TM RF-only board replay | 9 | 1.3 | 1.76 | 0 | 0.753 | 3.31 | 10.2 |
| TM · 350 MHz R2 | Native 5+1 fixed GLS | TM RF-only board replay | 9 | 1.2 | 1.62 | 0 | 0.753 | 3.32 | 10.2 |
| TM · 350 MHz R2 | Resistive 4+1, 0.5% load tolerance | TM RF-only board replay | 9 | 17.2 | 47.9 | 1 | 0.941 | 92.2 | 590 |
| TM · 350 MHz R2 | Resistive 4+1, 1% load tolerance | TM RF-only board replay | 9 | 18.3 | 52.1 | 0 | 0.933 | 86.6 | 561 |
| TM · 350 MHz R2 | Upstream series | TM RF-only board replay | 9 | 8.77 | 3.52 | 0 | 0.99 | 11.7 | 43.8 |
| TM · 350 MHz R2 | Upstream series with fitted shunt | TM RF-only board replay | 9 | 8.18 | 3.52 | 0 | 0.99 | 11.7 | 43.8 |
| TM · 350 MHz R2 | Deep series, no compensation | TM RF-only board replay | 9 | 8.48 | 3.48 | 0 | 0.99 | 11.3 | 42.2 |
| TM · 350 MHz R2 | Deep series, fixed protection | TM RF-only board replay | 9 | 8.48 | 1.88 | 0 | 0.903 | 3.67 | 14.2 |
| TM · 350 MHz R2 | Deep series, two-step compensation | TM RF-only board replay | 9 | 9.08 | 1.83 | 0 | 0.769 | 2.71 | 9.18 |
| TM · 350 MHz R3 | Known RF network, equal VNA time | TM RF-only board replay | 9 | 0.215 | 0.408 | 0 | 0.441 | 1.36 | 1.82 |
| TM · 350 MHz R3 | Stale offline SOLT | TM RF-only board replay | 9 | 133 | 69.8 | 0 | 0.513 | 1.45 | 2.07 |
| TM · 350 MHz R3 | Per-port refresh | TM RF-only board replay | 9 | 34.6 | 38.2 | 0 | 0.496 | 1.47 | 2.11 |
| TM · 350 MHz R3 | Seven-state shared-map plug-in | TM RF-only board replay | 9 | 121 | 70.6 | 0 | 0.753 | 3.31 | 10.2 |
| TM · 350 MHz R3 | Native 5+1 fixed GLS | TM RF-only board replay | 9 | 121 | 70.6 | 0 | 0.753 | 3.32 | 10.2 |
| TM · 350 MHz R3 | Resistive 4+1, 0.5% load tolerance | TM RF-only board replay | 9 | 231 | 316 | 1 | 0.941 | 92.2 | 590 |
| TM · 350 MHz R3 | Resistive 4+1, 1% load tolerance | TM RF-only board replay | 9 | 231 | 319 | 0 | 0.933 | 86.6 | 561 |
| TM · 350 MHz R3 | Upstream series | TM RF-only board replay | 9 | 52.5 | 20 | 0 | 0.989 | 11.1 | 41.4 |
| TM · 350 MHz R3 | Upstream series with fitted shunt | TM RF-only board replay | 9 | 15.7 | 20 | 0 | 0.989 | 11.1 | 41.4 |
| TM · 350 MHz R3 | Deep series, no compensation | TM RF-only board replay | 9 | 7.99 | 3.79 | 0 | 0.989 | 10.7 | 40 |
| TM · 350 MHz R3 | Deep series, fixed protection | TM RF-only board replay | 9 | 7.99 | 2.05 | 0 | 0.9 | 3.57 | 13.7 |
| TM · 350 MHz R3 | Deep series, two-step compensation | TM RF-only board replay | 9 | 8.55 | 2.03 | 0 | 0.758 | 2.64 | 8.86 |
