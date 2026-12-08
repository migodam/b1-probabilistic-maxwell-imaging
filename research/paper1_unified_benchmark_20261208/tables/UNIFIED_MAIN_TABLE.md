# 统一成像结果

结果表收录 696 条实验记录，逐件 CSV 保留母材料与观测编号。

H1 是未参与拟合的 VNA 端口组，H2 是未参与拟合的频率。TE 与 3D 只在留出交叉极化通道评分，以完整 Maxwell 模型和独立参考仪器重解各方法的材料。TM 使用原有留出频率与本轮屏蔽的当前端口。

材料列取已有候选的中位数。TE 与三维的波列取重解网格已收敛的母材料中位数。TM 的波列来自原参考分辨率下的独立重放。直接成对比较使用两侧都有相应指标的同一批母材料。

| 场景 | RF 标定 | 后端或模型 | 实验/有材料/可计波分/两波通过 | 材料 Rel-L2 | 目标内 Rel-L2 | 背景 RMS | IoU | H1 / σ | H2 / σ | 反演 s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TE R2 | Native 5+1 fixed GLS | DBIM–GN/LM | 6/6/6/6 | 0.544 | 0.53 | 0.209 | 0.819 | 0.868 | 1.03 | 20 |
| TE R2 | Native 5+1 fixed GLS | Port-TSOM | 6/6/6/0 | 0.913 | 0.904 | 0.224 | 0.229 | 1.18 | 3.82 | 12.9 |
| TE R2 | Native 5+1 fixed GLS | Port-FFT-TSOM | 6/6/6/0 | 0.563 | 0.538 | 0.325 | 0.623 | 0.846 | 1.8 | 19.6 |
| TE R2 | Native 5+1 fixed GLS | Shifted-state | 6/6/6/0 | 0.555 | 0.531 | 0.315 | 0.632 | 0.845 | 1.78 | 20 |
| TE R2 | Known RF network, identical science waves | DBIM–GN/LM | 6/6/6/6 | 0.506 | 0.494 | 0.206 | 0.846 | 0.867 | 0.986 | 20.1 |
| TE R2 | Known RF network, identical science waves | Port-TSOM | 6/6/6/0 | 0.913 | 0.904 | 0.224 | 0.234 | 1.18 | 3.81 | 12.8 |
| TE R2 | Known RF network, identical science waves | Port-FFT-TSOM | 6/6/6/0 | 0.563 | 0.538 | 0.325 | 0.623 | 0.847 | 1.78 | 19.6 |
| TE R2 | Known RF network, identical science waves | Shifted-state | 6/6/6/0 | 0.555 | 0.531 | 0.316 | 0.633 | 0.846 | 1.76 | 20 |
| TE R2 | Native 5+1 fixed GLS | DBIM–GN/LM, Coupled point dipoles | 6/6/6/5 | 0.568 | 0.554 | 0.217 | 0.824 | 0.869 | 1.04 | 20 |
| TE R2 | Native 5+1 fixed GLS | DBIM–GN/LM, No port feedback | 6/6/6/1 | 0.738 | 0.674 | 0.664 | 0.638 | 0.902 | 1.25 | 20 |
| TE R2 | Native 5+1 fixed GLS | DBIM–GN/LM, No direct longitudinal term | 6/6/6/0 | 0.883 | 0.85 | 0.422 | 0.272 | 1.17 | 3.36 | 12.7 |
| 3D R2 | Native 5+1 fixed GLS | Port-TSOM | 6/6/6/0 | 0.938 | 0.93 | 0.278 | 0.0896 | 17 | 7.84 | 20 |
| 3D R2 | Native 5+1 fixed GLS | Port-FFT-TSOM | 6/6/6/0 | 0.849 | 0.807 | 0.601 | 0.351 | 10 | 4.83 | 20 |
| 3D R2 | Native 5+1 fixed GLS | Shifted-state | 6/6/6/0 | 0.843 | 0.8 | 0.613 | 0.355 | 9.71 | 4.76 | 20.1 |
| 3D R2 | Native 5+1 fixed GLS | DBIM–GN/LM | 6/6/6/0 | 0.606 | 0.576 | 0.417 | 0.643 | 4.1 | 1.74 | 20 |
| 3D R2 | Known RF network, identical science waves | Port-TSOM | 6/6/6/0 | 0.938 | 0.93 | 0.279 | 0.0896 | 17 | 7.84 | 20 |
| 3D R2 | Known RF network, identical science waves | Port-FFT-TSOM | 6/6/6/0 | 0.849 | 0.807 | 0.602 | 0.351 | 10 | 4.85 | 20.1 |
| 3D R2 | Known RF network, identical science waves | Shifted-state | 6/6/6/0 | 0.843 | 0.8 | 0.612 | 0.354 | 9.71 | 4.78 | 20 |
| 3D R2 | Known RF network, identical science waves | DBIM–GN/LM | 6/6/6/0 | 0.607 | 0.578 | 0.433 | 0.634 | 4.51 | 1.82 | 20.1 |
| 3D R2 | Native 5+1 fixed GLS | DBIM–GN/LM, Coupled point dipoles | 6/6/6/0 | 0.634 | 0.608 | 0.412 | 0.641 | 6.01 | 2.02 | 20.1 |
| 3D R2 | Native 5+1 fixed GLS | DBIM–GN/LM, No port feedback | 6/6/6/0 | 0.922 | 0.754 | 1.29 | 0.314 | 15.3 | 7.05 | 20.1 |
| 3D R2 | Native 5+1 fixed GLS | DBIM–GN/LM, No cross-polarized increment | 6/6/6/0 | 0.863 | 0.77 | 0.916 | 0.337 | 13.2 | 6.54 | 20.1 |
| TE R1 | Known RF network, equal VNA time | DBIM–GN/LM | 6/6/6/6 | 0.506 | 0.497 | 0.196 | 0.889 | 0.867 | 0.97 | 20.1 |
| TE R1 | Stale offline SOLT | DBIM–GN/LM | 6/6/6/6 | 0.513 | 0.504 | 0.194 | 0.884 | 0.866 | 0.967 | 20.1 |
| TE R1 | Per-port refresh | DBIM–GN/LM | 6/6/6/6 | 0.56 | 0.529 | 0.323 | 0.818 | 0.858 | 1.07 | 20 |
| TE R1 | Seven-state shared-map plug-in | DBIM–GN/LM | 6/6/6/6 | 0.532 | 0.519 | 0.217 | 0.826 | 0.86 | 1.02 | 20 |
| TE R1 | Native 5+1 fixed GLS | DBIM–GN/LM | 6/6/6/6 | 0.526 | 0.513 | 0.212 | 0.839 | 0.861 | 1.01 | 20 |
| TE R1 | Deep series, two-step compensation | DBIM–GN/LM | 6/6/6/4 | 0.579 | 0.531 | 0.23 | 0.799 | 0.89 | 1.05 | 20 |
| TE R2 | Known RF network, equal VNA time | DBIM–GN/LM | 6/6/6/6 | 0.506 | 0.496 | 0.187 | 0.867 | 0.869 | 0.972 | 20.1 |
| TE R2 | Stale offline SOLT | DBIM–GN/LM | 6/6/6/2 | 0.773 | 0.681 | 0.718 | 0.61 | 0.864 | 1.21 | 20 |
| TE R2 | Per-port refresh | DBIM–GN/LM | 6/6/6/3 | 0.792 | 0.674 | 0.714 | 0.582 | 0.874 | 1.22 | 20 |
| TE R2 | Seven-state shared-map plug-in | DBIM–GN/LM | 6/6/6/6 | 0.54 | 0.525 | 0.211 | 0.821 | 0.865 | 1.03 | 20.1 |
| TE R2 | Deep series, two-step compensation | DBIM–GN/LM | 6/6/6/4 | 0.582 | 0.559 | 0.217 | 0.765 | 0.899 | 1.07 | 20 |
| TE R3 | Known RF network, equal VNA time | DBIM–GN/LM | 6/6/6/6 | 0.509 | 0.499 | 0.183 | 0.862 | 0.875 | 0.974 | 20 |
| TE R3 | Stale offline SOLT | DBIM–GN/LM | 6/6/6/0 | 1.78 | 0.908 | 2.33 | 0.104 | 2.09 | 13.1 | 17.6 |
| TE R3 | Per-port refresh | DBIM–GN/LM | 6/6/6/0 | 1.03 | 1 | 0.374 | 0 | 1.79 | 6.17 | 2.02 |
| TE R3 | Seven-state shared-map plug-in | DBIM–GN/LM | 6/6/6/0 | 1.96 | 0.863 | 2.64 | 0.142 | 2.01 | 15.2 | 18.5 |
| TE R3 | Native 5+1 fixed GLS | DBIM–GN/LM | 6/6/6/0 | 1.96 | 0.867 | 2.64 | 0.139 | 2 | 15.2 | 19.3 |
| TE R3 | Deep series, two-step compensation | DBIM–GN/LM | 6/6/6/3 | 0.538 | 0.528 | 0.249 | 0.773 | 0.908 | 1.13 | 20 |
| 3D R1 | Stale offline SOLT | DBIM–GN/LM | 6/6/6/0 | 0.614 | 0.584 | 0.43 | 0.627 | 4.29 | 1.81 | 20.2 |
| 3D R1 | Per-port refresh | DBIM–GN/LM | 6/6/6/0 | 0.607 | 0.577 | 0.421 | 0.631 | 4.35 | 1.82 | 20.1 |
| 3D R1 | Seven-state shared-map plug-in | DBIM–GN/LM | 6/6/6/0 | 0.603 | 0.575 | 0.437 | 0.633 | 4.36 | 1.76 | 20.2 |
| 3D R1 | Native 5+1 fixed GLS | DBIM–GN/LM | 6/6/6/0 | 0.609 | 0.579 | 0.42 | 0.633 | 4.23 | 1.8 | 20.1 |
| 3D R1 | Deep series, two-step compensation | DBIM–GN/LM | 6/6/6/0 | 0.611 | 0.58 | 0.444 | 0.618 | 5.37 | 1.98 | 20.1 |
| 3D R1 | Known RF network, equal VNA time | DBIM–GN/LM | 6/6/6/0 | 0.614 | 0.584 | 0.443 | 0.632 | 4.52 | 1.8 | 20.1 |
| 3D R2 | Stale offline SOLT | DBIM–GN/LM | 6/6/6/0 | 0.788 | 0.704 | 0.679 | 0.442 | 10.6 | 4.54 | 20.1 |
| 3D R2 | Per-port refresh | DBIM–GN/LM | 6/6/6/0 | 0.69 | 0.644 | 0.493 | 0.538 | 8.12 | 3.51 | 20.1 |
| 3D R2 | Seven-state shared-map plug-in | DBIM–GN/LM | 6/6/6/0 | 0.593 | 0.565 | 0.427 | 0.648 | 4.48 | 1.75 | 20.1 |
| 3D R2 | Deep series, two-step compensation | DBIM–GN/LM | 6/6/6/0 | 0.63 | 0.597 | 0.453 | 0.607 | 5.33 | 2.09 | 20.2 |
| 3D R2 | Known RF network, equal VNA time | DBIM–GN/LM | 6/6/6/0 | 0.596 | 0.567 | 0.444 | 0.627 | 4.47 | 1.81 | 20.1 |
| 3D R3 | Stale offline SOLT | DBIM–GN/LM | 6/6/5/0 | 1.9 | 0.954 | 3.97 | 0.0312 | 68 | 29 | 20.2 |
| 3D R3 | Per-port refresh | DBIM–GN/LM | 6/6/6/0 | 1.79 | 0.876 | 3.57 | 0.0736 | 42 | 23.8 | 20.2 |
| 3D R3 | Seven-state shared-map plug-in | DBIM–GN/LM | 6/6/5/0 | 1.87 | 0.952 | 3.91 | 0.0337 | 65.9 | 29 | 20.2 |
| 3D R3 | Native 5+1 fixed GLS | DBIM–GN/LM | 6/6/5/0 | 1.87 | 0.953 | 3.9 | 0.0326 | 65.5 | 29.2 | 20.2 |
| 3D R3 | Deep series, two-step compensation | DBIM–GN/LM | 6/6/6/0 | 0.637 | 0.605 | 0.443 | 0.611 | 5.34 | 2.08 | 20.1 |
| 3D R3 | Known RF network, equal VNA time | DBIM–GN/LM | 6/6/6/0 | 0.615 | 0.585 | 0.432 | 0.624 | 4.24 | 1.82 | 20.1 |
| TE R1 | Resistive 4+1, 0.5% load tolerance | DBIM–GN/LM | 6/6/6/0 | 0.867 | 0.704 | 0.825 | 0.559 | 0.868 | 1.53 | 20 |
| TE R1 | Resistive 4+1, 1% load tolerance | DBIM–GN/LM | 6/6/6/1 | 0.761 | 0.655 | 0.726 | 0.612 | 0.851 | 1.78 | 20 |
| TE R1 | Upstream series | DBIM–GN/LM | 6/6/6/5 | 0.554 | 0.536 | 0.281 | 0.79 | 0.868 | 0.987 | 20 |
| TE R1 | Upstream series with fitted shunt | DBIM–GN/LM | 6/6/6/5 | 0.608 | 0.59 | 0.302 | 0.739 | 0.869 | 1.03 | 20 |
| TE R1 | Deep series, no compensation | DBIM–GN/LM | 6/6/6/5 | 0.589 | 0.559 | 0.258 | 0.796 | 0.88 | 0.976 | 20 |
| TE R1 | Deep series, fixed protection | DBIM–GN/LM | 6/6/6/5 | 0.586 | 0.551 | 0.289 | 0.758 | 0.88 | 1.01 | 20.1 |
| TE R1 | Immediate joint RF fit | DBIM–GN/LM | 6/6/6/6 | 0.445 | 0.431 | 0.264 | 0.859 | 0.862 | 1.01 | 20 |
| TE R1 | Fisher-constrained RF fit | DBIM–GN/LM | 6/6/6/6 | 0.446 | 0.433 | 0.251 | 0.867 | 0.861 | 1 | 20 |
| TE R2 | Resistive 4+1, 0.5% load tolerance | DBIM–GN/LM | 6/6/6/0 | 0.851 | 0.717 | 0.781 | 0.53 | 0.873 | 1.59 | 20.1 |
| TE R2 | Resistive 4+1, 1% load tolerance | DBIM–GN/LM | 6/6/6/0 | 0.933 | 0.745 | 0.852 | 0.422 | 0.91 | 1.84 | 20 |
| TE R2 | Upstream series | DBIM–GN/LM | 6/6/6/5 | 0.579 | 0.559 | 0.315 | 0.771 | 0.878 | 1.03 | 20.1 |
| TE R2 | Upstream series with fitted shunt | DBIM–GN/LM | 6/6/6/5 | 0.632 | 0.612 | 0.305 | 0.735 | 0.882 | 1.06 | 20.1 |
| TE R2 | Deep series, no compensation | DBIM–GN/LM | 6/6/6/5 | 0.576 | 0.537 | 0.285 | 0.8 | 0.889 | 1 | 20 |
| TE R2 | Deep series, fixed protection | DBIM–GN/LM | 6/6/6/5 | 0.603 | 0.558 | 0.288 | 0.782 | 0.889 | 1.03 | 20 |
| TE R2 | Immediate joint RF fit | DBIM–GN/LM | 6/6/6/6 | 0.459 | 0.447 | 0.236 | 0.86 | 0.862 | 1.02 | 20 |
| TE R2 | Fisher-constrained RF fit | DBIM–GN/LM | 6/6/6/6 | 0.469 | 0.456 | 0.251 | 0.849 | 0.862 | 1.02 | 20.1 |
| TE R3 | Resistive 4+1, 0.5% load tolerance | DBIM–GN/LM | 6/6/6/0 | 2.4 | 0.784 | 4.53 | 0.122 | 3.43 | 18.5 | 20.1 |
| TE R3 | Resistive 4+1, 1% load tolerance | DBIM–GN/LM | 6/6/6/0 | 2.36 | 0.857 | 4.13 | 0.111 | 1.77 | 15.4 | 20 |
| TE R3 | Upstream series | DBIM–GN/LM | 6/6/6/0 | 1.01 | 1 | 0.261 | 0 | 1.57 | 5.08 | 0.418 |
| TE R3 | Upstream series with fitted shunt | DBIM–GN/LM | 6/6/6/0 | 1.97 | 0.989 | 3.21 | 0.0109 | 1.58 | 12.5 | 20 |
| TE R3 | Deep series, no compensation | DBIM–GN/LM | 6/6/6/5 | 0.573 | 0.559 | 0.248 | 0.789 | 0.907 | 1.02 | 20 |
| TE R3 | Deep series, fixed protection | DBIM–GN/LM | 6/6/6/5 | 0.621 | 0.595 | 0.293 | 0.76 | 0.911 | 1.05 | 20 |
| TE R3 | Immediate joint RF fit | DBIM–GN/LM | 6/6/6/0 | 2.41 | 0.722 | 3.85 | 0.151 | 2.92 | 19.7 | 20.1 |
| TE R3 | Fisher-constrained RF fit | DBIM–GN/LM | 6/6/6/0 | 1.92 | 0.858 | 2.69 | 0.154 | 2.55 | 21.6 | 20 |
| 3D R1 | Resistive 4+1, 0.5% load tolerance | DBIM–GN/LM | 6/6/6/0 | 0.675 | 0.639 | 0.64 | 0.487 | 10.5 | 3.23 | 20.1 |
| 3D R1 | Resistive 4+1, 1% load tolerance | DBIM–GN/LM | 6/6/6/0 | 0.713 | 0.638 | 0.655 | 0.491 | 8.26 | 4.07 | 20.1 |
| 3D R1 | Upstream series | DBIM–GN/LM | 6/6/6/0 | 0.626 | 0.593 | 0.498 | 0.583 | 5.62 | 2.18 | 20.1 |
| 3D R1 | Upstream series with fitted shunt | DBIM–GN/LM | 6/6/6/0 | 0.648 | 0.606 | 0.515 | 0.584 | 6.34 | 2.06 | 20.2 |
| 3D R1 | Deep series, no compensation | DBIM–GN/LM | 6/6/6/0 | 0.641 | 0.602 | 0.493 | 0.606 | 5.8 | 2.13 | 20.1 |
| 3D R1 | Deep series, fixed protection | DBIM–GN/LM | 6/6/6/0 | 0.637 | 0.599 | 0.491 | 0.608 | 5.74 | 2.16 | 20.1 |
| 3D R1 | Immediate joint RF fit | DBIM–GN/LM | 6/6/6/0 | 0.59 | 0.564 | 0.394 | 0.665 | 3.66 | 1.6 | 20.2 |
| 3D R1 | Fisher-constrained RF fit | DBIM–GN/LM | 6/6/6/0 | 0.583 | 0.558 | 0.394 | 0.667 | 3.6 | 1.62 | 20 |
| 3D R2 | Resistive 4+1, 0.5% load tolerance | DBIM–GN/LM | 6/6/6/0 | 0.702 | 0.633 | 0.659 | 0.489 | 9.02 | 3.79 | 20.1 |
| 3D R2 | Resistive 4+1, 1% load tolerance | DBIM–GN/LM | 6/6/6/0 | 0.776 | 0.691 | 0.801 | 0.423 | 9.66 | 4.66 | 20.1 |
| 3D R2 | Upstream series | DBIM–GN/LM | 6/6/6/0 | 0.627 | 0.591 | 0.504 | 0.587 | 5.71 | 2.2 | 20.1 |
| 3D R2 | Upstream series with fitted shunt | DBIM–GN/LM | 6/6/6/0 | 0.62 | 0.584 | 0.493 | 0.592 | 5.73 | 2.08 | 20.1 |
| 3D R2 | Deep series, no compensation | DBIM–GN/LM | 6/6/6/0 | 0.627 | 0.59 | 0.503 | 0.587 | 5.53 | 2.13 | 20.2 |
| 3D R2 | Deep series, fixed protection | DBIM–GN/LM | 6/6/6/0 | 0.639 | 0.603 | 0.476 | 0.615 | 5.54 | 2.04 | 20.1 |
| 3D R2 | Immediate joint RF fit | DBIM–GN/LM | 6/6/6/0 | 0.573 | 0.549 | 0.388 | 0.675 | 3.72 | 1.6 | 20.1 |
| 3D R2 | Fisher-constrained RF fit | DBIM–GN/LM | 6/6/6/0 | 0.588 | 0.563 | 0.381 | 0.668 | 3.61 | 1.58 | 20.2 |
| 3D R3 | Resistive 4+1, 0.5% load tolerance | DBIM–GN/LM | 6/6/4/0 | 1.48 | 0.97 | 2.69 | 0.0294 | 41.6 | 12.6 | 20.2 |
| 3D R3 | Resistive 4+1, 1% load tolerance | DBIM–GN/LM | 6/6/6/0 | 1.5 | 0.977 | 2.71 | 0.0198 | 51.8 | 15.6 | 20.1 |
| 3D R3 | Upstream series | DBIM–GN/LM | 6/6/6/0 | 0.852 | 0.726 | 1.08 | 0.265 | 12.7 | 10.9 | 20.1 |
| 3D R3 | Upstream series with fitted shunt | DBIM–GN/LM | 6/6/6/0 | 0.665 | 0.628 | 0.518 | 0.522 | 7.65 | 3.31 | 20.1 |
| 3D R3 | Deep series, no compensation | DBIM–GN/LM | 6/6/6/0 | 0.628 | 0.592 | 0.485 | 0.592 | 5.54 | 2.14 | 20.1 |
| 3D R3 | Deep series, fixed protection | DBIM–GN/LM | 6/6/6/0 | 0.651 | 0.617 | 0.475 | 0.589 | 5.5 | 2.08 | 20.1 |
| 3D R3 | Immediate joint RF fit | DBIM–GN/LM | 6/6/0/0 | 2.31 | 0.674 | 5.24 | 0.118 | — | — | 20.2 |
| 3D R3 | Fisher-constrained RF fit | DBIM–GN/LM | 6/6/2/0 | 1.66 | 0.908 | 3.53 | 0.0567 | 30.5 | 12.4 | 20.1 |
| TM Classic | Native 5+1 fixed GLS | DBIM–GN/LM | 4/4/4/— | 0.399 | 0.291 | 0.237 | 0.745 | 7.45 | 13.4 | 1.64 |
| TM Classic | Native 5+1 fixed GLS | Port-FFT-TSOM | 4/4/4/— | 0.46 | 0.337 | 0.272 | 0.603 | 19.2 | 19.5 | 1.56 |
| TM Classic | Native 5+1 fixed GLS | Shifted-state | 4/4/4/— | 0.43 | 0.316 | 0.257 | 0.621 | 14.2 | 18.5 | 1.58 |
| TM Classic | Native 5+1 fixed GLS | Port-TSOM | 4/4/4/— | 0.458 | 0.332 | 0.272 | 0.605 | 18.4 | 18.9 | 2.28 |
| TM Classic | Known RF network, identical science waves | DBIM–GN/LM | 4/4/4/— | 0.379 | 0.273 | 0.222 | 0.733 | 6.14 | 10.2 | 1.59 |
| TM Classic | Known RF network, identical science waves | Port-FFT-TSOM | 4/4/4/— | 0.459 | 0.331 | 0.272 | 0.605 | 17.1 | 18.7 | 1.56 |
| TM Classic | Known RF network, identical science waves | Shifted-state | 4/4/4/— | 0.425 | 0.307 | 0.252 | 0.628 | 14.8 | 17.1 | 1.59 |
| TM Classic | Known RF network, identical science waves | Port-TSOM | 4/4/4/— | 0.457 | 0.326 | 0.271 | 0.607 | 16.5 | 18.3 | 2.23 |
| TM Strong | Native 5+1 fixed GLS | DBIM–GN/LM | 5/5/5/— | 0.486 | 0.345 | 0.697 | 0.633 | 14.1 | 26.6 | 1.68 |
| TM Strong | Native 5+1 fixed GLS | Port-FFT-TSOM | 5/5/5/— | 0.718 | 0.618 | 0.429 | 0.419 | 47.4 | 51.9 | 1.54 |
| TM Strong | Native 5+1 fixed GLS | Shifted-state | 5/5/5/— | 0.529 | 0.396 | 0.655 | 0.526 | 32.3 | 46.8 | 1.65 |
| TM Strong | Native 5+1 fixed GLS | Port-TSOM | 5/5/5/— | 0.737 | 0.64 | 0.399 | 0.412 | 51.6 | 54.3 | 2.21 |
| TM Strong | Known RF network, identical science waves | DBIM–GN/LM | 5/5/5/— | 0.429 | 0.325 | 0.643 | 0.618 | 8.23 | 20.2 | 1.64 |
| TM Strong | Known RF network, identical science waves | Port-FFT-TSOM | 5/5/5/— | 0.688 | 0.58 | 0.424 | 0.412 | 45.1 | 50.6 | 1.53 |
| TM Strong | Known RF network, identical science waves | Shifted-state | 5/5/5/— | 0.54 | 0.406 | 0.665 | 0.502 | 35.8 | 46.2 | 1.63 |
| TM Strong | Known RF network, identical science waves | Port-TSOM | 5/5/5/— | 0.691 | 0.586 | 0.407 | 0.412 | 53.3 | 52.1 | 2.25 |
