# 路线 B 实验大表

材料和场误差越低越好。带真值的算子与空间表仅用于开发诊断。单频在线选择只用当时已完成的无损盘元正演训练目标。

## 表 1　实际低频种子的算子缺陷

| 观测 | 参考 | 算子 | γL | 原 VIE 缺陷 | 相对响应误差 | 材料项 | Green 项 | 伴随误差 |
|---|---|---|---|---|---|---|---|---|
| austria_eps4_400MHz | oracle | exact | — | 7.719e-15 | 0 | — | — | 1.029e-14 |
| austria_eps4_400MHz | oracle | pde9 | 0 | 0.8141 | 0.2973 | — | — | 3.48e-15 |
| austria_eps4_400MHz | oracle | pde9 | 0.25 | 0.8111 | 0.3019 | — | — | 6.345e-15 |
| austria_eps4_400MHz | oracle | pde9 | 1 | 1.042 | 0.4469 | — | — | 5.422e-15 |
| austria_eps4_400MHz | oracle | pde9 | 2 | 1.446 | 0.611 | — | — | 3.988e-15 |
| austria_eps4_400MHz | oracle | pde5 | 1 | 1.015 | 0.5655 | — | — | 3.043e-15 |
| austria_eps4_400MHz | oracle | local4 | 1 | 6.654 | 1.024 | — | — | 1.411e-15 |
| austria_eps4_400MHz | early | pde9 | 1 | 2.774 | 1.032 | 2.625 | 0.6679 | 5.445e-15 |
| austria_eps7_400MHz | oracle | exact | — | 2.02e-14 | 0 | — | — | 3.36e-15 |
| austria_eps7_400MHz | oracle | pde9 | 0 | 1.685 | 0.9151 | — | — | 9.254e-15 |
| austria_eps7_400MHz | oracle | pde9 | 0.25 | 1.64 | 0.7745 | — | — | 3.856e-15 |
| austria_eps7_400MHz | oracle | pde9 | 1 | 1.871 | 0.5586 | — | — | 1.742e-15 |
| austria_eps7_400MHz | oracle | pde9 | 2 | 2.44 | 0.5668 | — | — | 5.378e-15 |
| austria_eps7_400MHz | oracle | pde5 | 1 | 2.021 | 0.9774 | — | — | 1.481e-15 |
| austria_eps7_400MHz | oracle | local4 | 1 | 18.23 | 1.043 | — | — | 1.9e-15 |
| austria_eps7_400MHz | early | pde9 | 1 | 7.22 | 1.052 | 6.911 | 1.051 | 1.272e-15 |
| part2_main_0012__6l | oracle | exact | — | 7.593e-15 | 0 | — | — | 1.72e-15 |
| part2_main_0012__6l | oracle | pde9 | 0 | 0.5606 | 0.5939 | — | — | 3.929e-15 |
| part2_main_0012__6l | oracle | pde9 | 0.25 | 0.5204 | 0.5118 | — | — | 1.075e-15 |
| part2_main_0012__6l | oracle | pde9 | 1 | 0.5559 | 0.4595 | — | — | 1.452e-15 |
| part2_main_0012__6l | oracle | pde9 | 2 | 0.7202 | 0.535 | — | — | 2.734e-16 |
| part2_main_0012__6l | oracle | pde5 | 1 | 0.633 | 0.9864 | — | — | 3.221e-15 |
| part2_main_0012__6l | oracle | local4 | 1 | 3.589 | 1.021 | — | — | 9.193e-16 |
| part2_main_0012__6l | early | pde9 | 1 | 0.8989 | 0.9221 | 0.8817 | 0.2576 | 3.255e-15 |
| va1_hold_016__full10 | oracle | exact | — | 3.555e-14 | 0 | — | — | 7.08e-15 |
| va1_hold_016__full10 | oracle | pde9 | 0 | 1.684 | 1.037 | — | — | 4.143e-15 |
| va1_hold_016__full10 | oracle | pde9 | 0.25 | 1.61 | 0.9271 | — | — | 7.796e-15 |
| va1_hold_016__full10 | oracle | pde9 | 1 | 1.928 | 0.8038 | — | — | 6.803e-15 |
| va1_hold_016__full10 | oracle | pde9 | 2 | 2.565 | 0.8056 | — | — | 1.542e-15 |
| va1_hold_016__full10 | oracle | pde5 | 1 | 1.949 | 1.018 | — | — | 1.707e-15 |
| va1_hold_016__full10 | oracle | local4 | 1 | 12.16 | 1.005 | — | — | 2.132e-15 |
| va1_hold_016__full10 | early | pde9 | 1 | 3.414 | 0.9958 | 3.328 | 0.308 | 1.418e-15 |

## 表 2　同秩空间误差比

保护 24 个 Fourier 方向，总暗秩 48。各臂共同仿射锚。先在同一独立材料内求平均，再对材料取中位数。IoU 报绝对差。分母为各自的同秩 Fourier。

| 种子 | 参考 | 空间 | 响应 | 物体数 | 电流 | 场 | 状态 | 加权状态 | 材料全图 | 目标内部 | IoU 差 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| low | oracle | Hard | exact | 5 | 0.804 | 0.792 | 0.7608 | 0.6824 | 0.1063 | 0.1057 | 0.8714 |
| low | oracle | Hard | pde9 | 5 | 0.8414 | 0.819 | 0.8072 | 0.7002 | 0.1284 | 0.1458 | 0.8456 |
| low | oracle | Hard | TQ | 5 | 0.9443 | 0.875 | 0.8567 | 0.7819 | 0.2495 | 0.2459 | 0.7985 |
| low | oracle | Soft | exact | 5 | 0.8153 | 0.7868 | 0.8001 | 0.7175 | 0.09615 | 0.09585 | 0.7978 |
| low | oracle | Soft | pde9 | 5 | 0.8493 | 0.8287 | 0.8067 | 0.6987 | 0.1502 | 0.1503 | 0.7967 |
| low | oracle | Soft | TQ | 5 | 1.092 | 0.9207 | 0.8637 | 0.7185 | 0.1843 | 0.1851 | 0.7956 |
| low | early | Hard | exact | 5 | 0.9984 | 1.004 | 1.004 | 1.029 | 0.9357 | 0.9797 | 0.00708 |
| low | early | Hard | pde9 | 5 | 0.9976 | 1.003 | 1.005 | 1.029 | 0.9354 | 0.9648 | 0.00708 |
| low | early | Hard | TQ | 5 | 0.9969 | 1.012 | 1.041 | 1.03 | 0.9336 | 0.9334 | 0.009717 |
| low | early | Soft | exact | 5 | 1 | 1.014 | 1.094 | 1.043 | 0.9714 | 0.9709 | 0 |
| low | early | Soft | pde9 | 5 | 0.9992 | 1.01 | 1.097 | 1.04 | 0.9647 | 0.964 | 0 |
| low | early | Soft | TQ | 5 | 0.9994 | 1.016 | 1.108 | 1.05 | 0.9633 | 0.9626 | 0.001418 |
| annulus | oracle | Hard | exact | 5 | 0.882 | 0.9735 | 0.9897 | 0.9911 | 0.3063 | 0.306 | 0.8105 |
| annulus | oracle | Hard | pde9 | 5 | 0.9608 | 1.004 | 1.005 | 1.001 | 0.5188 | 0.5187 | 0.7595 |
| annulus | oracle | Hard | TQ | 5 | 1.013 | 1.022 | 1.049 | 1.024 | 0.531 | 0.531 | 0.6359 |
| annulus | oracle | Soft | exact | 5 | 0.9443 | 1.012 | 1.081 | 1.038 | 0.2509 | 0.2502 | 0.6362 |
| annulus | oracle | Soft | pde9 | 5 | 0.9928 | 1.02 | 1.055 | 1.027 | 0.3626 | 0.362 | 0.5919 |
| annulus | oracle | Soft | TQ | 5 | 1.007 | 1.018 | 1.055 | 1.026 | 0.2829 | 0.2822 | 0.6948 |
| annulus | early | Hard | exact | 5 | 1 | 1.009 | 1.039 | 1.039 | 1.003 | 1.003 | 0 |
| annulus | early | Hard | pde9 | 5 | 1 | 1.01 | 1.036 | 1.04 | 1.001 | 1.001 | 0 |
| annulus | early | Hard | TQ | 5 | 1.001 | 1.013 | 1.046 | 1.041 | 0.9948 | 1.004 | 0.000885 |
| annulus | early | Soft | exact | 5 | 1 | 1.015 | 1.066 | 1.05 | 0.9874 | 0.9875 | 0 |
| annulus | early | Soft | pde9 | 5 | 1 | 1.007 | 1.055 | 1.028 | 0.944 | 0.9439 | 0 |
| annulus | early | Soft | TQ | 5 | 1 | 1.013 | 1.056 | 1.028 | 0.9971 | 0.9973 | 0 |
| residual | oracle | Hard | exact | 5 | 0.816 | 0.831 | 0.9794 | 0.9602 | 0.2578 | 0.2571 | 0.7709 |
| residual | oracle | Hard | pde9 | 5 | 0.8951 | 0.9038 | 1.008 | 0.9939 | 0.3855 | 0.4346 | 0.5896 |
| residual | oracle | Hard | TQ | 5 | 0.9195 | 0.9534 | 1.058 | 1.048 | 0.3638 | 0.3607 | 0.6579 |
| residual | oracle | Soft | exact | 5 | 0.8927 | 0.8746 | 1.045 | 1.029 | 0.2631 | 0.2627 | 0.7181 |
| residual | oracle | Soft | pde9 | 5 | 0.9194 | 0.9094 | 1.034 | 1.03 | 0.372 | 0.3607 | 0.677 |
| residual | oracle | Soft | TQ | 5 | 0.956 | 0.9492 | 1.046 | 1.037 | 0.3296 | 0.314 | 0.6684 |
| residual | early | Hard | exact | 5 | 0.9996 | 0.9937 | 1.044 | 1.096 | 0.9531 | 0.9521 | 0.002837 |
| residual | early | Hard | pde9 | 5 | 0.9993 | 0.9905 | 1.013 | 1.071 | 0.9505 | 0.9495 | 0.004255 |
| residual | early | Hard | TQ | 5 | 1 | 0.998 | 1.04 | 1.122 | 0.9513 | 0.9503 | 0 |
| residual | early | Soft | exact | 5 | 0.9985 | 0.9841 | 1.015 | 1.084 | 0.93 | 0.9298 | 0 |
| residual | early | Soft | pde9 | 5 | 0.9981 | 0.9776 | 0.9817 | 1.075 | 0.8993 | 0.8974 | 0 |
| residual | early | Soft | TQ | 5 | 0.9989 | 0.9766 | 1.005 | 1.062 | 0.9181 | 0.9178 | 0.01458 |
| residual_full | oracle | Hard | exact | 5 | 0.8175 | 0.8281 | 0.9438 | 0.9076 | 0.2471 | 0.2461 | 0.8401 |
| residual_full | oracle | Hard | pde9 | 5 | 0.8832 | 0.8839 | 0.9771 | 0.9365 | 0.3383 | 0.3648 | 0.7675 |
| residual_full | oracle | Hard | TQ | 5 | 0.9472 | 0.9057 | 1.038 | 0.9668 | 0.3931 | 0.4035 | 0.8011 |
| residual_full | oracle | Soft | exact | 5 | 0.8621 | 0.8478 | 0.966 | 0.9887 | 0.2397 | 0.2332 | 0.7467 |
| residual_full | oracle | Soft | pde9 | 5 | 0.9086 | 0.8888 | 0.9654 | 0.9918 | 0.3522 | 0.3518 | 0.7214 |
| residual_full | oracle | Soft | TQ | 5 | 0.9864 | 0.9254 | 0.9641 | 0.9931 | 0.297 | 0.2965 | 0.7564 |
| residual_full | early | Hard | exact | 5 | 0.9994 | 0.9797 | 1.033 | 1.034 | 0.937 | 0.9364 | 0.007092 |
| residual_full | early | Hard | pde9 | 5 | 0.9991 | 0.9749 | 1.008 | 1.036 | 0.9361 | 0.9332 | 0.008511 |
| residual_full | early | Hard | TQ | 5 | 0.9978 | 0.9673 | 0.9991 | 1.018 | 0.9143 | 0.9117 | 0 |
| residual_full | early | Soft | exact | 5 | 0.9983 | 0.9821 | 0.9714 | 1.08 | 0.9102 | 0.9099 | 0.0189 |
| residual_full | early | Soft | pde9 | 5 | 0.998 | 0.9752 | 0.9701 | 1.069 | 0.8693 | 0.8679 | 0.02356 |
| residual_full | early | Soft | TQ | 5 | 0.9976 | 0.978 | 0.9744 | 1.058 | 0.9187 | 0.9183 | 0.01778 |

逐条件、秩、投影和无传播臂见 [原表](LAYER2_MATCHED_RATIOS.csv) 与 [物体层表](LAYER2_OBJECT_SUMMARY.csv)。

## 表 3　同点完整实材料 Schur 谱

| 观测 | 空间 | 材料维数 | 数值秩 | 最小 | 中位 | 最大 |
|---|---|---|---|---|---|---|
| austria_eps4_400MHz | oracle_fourier_hard | 1024 | 1024 | 0.0001651 | 0.01471 | 0.04134 |
| austria_eps4_400MHz | oracle_fourier_soft | 1024 | 1024 | 0.0001651 | 0.01471 | 0.04134 |
| austria_eps4_400MHz | oracle_pde9_hard | 1024 | 1024 | 0.000162 | 0.01503 | 0.04134 |
| austria_eps4_400MHz | oracle_pde9_soft | 1024 | 1024 | 0.0001619 | 0.01502 | 0.04134 |
| austria_eps4_400MHz | oracle_exact_hard | 1024 | 1024 | 0.0001616 | 0.01504 | 0.04134 |
| austria_eps4_400MHz | oracle_exact_soft | 1024 | 1024 | 0.0001615 | 0.01504 | 0.04134 |
| austria_eps4_400MHz | early_fourier_hard | 1024 | 1024 | 0.0001651 | 0.01471 | 0.04134 |
| austria_eps4_400MHz | early_fourier_soft | 1024 | 1024 | 0.0001651 | 0.01471 | 0.04134 |
| austria_eps4_400MHz | early_pde9_hard | 1024 | 1024 | 0.0001653 | 0.01496 | 0.04124 |
| austria_eps4_400MHz | early_pde9_soft | 1024 | 1024 | 0.0001652 | 0.01495 | 0.04124 |
| austria_eps4_400MHz | early_exact_hard | 1024 | 1024 | 0.0001653 | 0.01496 | 0.04124 |
| austria_eps4_400MHz | early_exact_soft | 1024 | 1024 | 0.0001652 | 0.01496 | 0.04124 |
| part2_main_0012__6l | oracle_fourier_hard | 2304 | 2304 | 0.0001362 | 0.019 | 0.03863 |
| part2_main_0012__6l | oracle_fourier_soft | 2304 | 2304 | 0.0001361 | 0.019 | 0.03863 |
| part2_main_0012__6l | oracle_pde9_hard | 2304 | 2304 | 0.0001363 | 0.01911 | 0.03873 |
| part2_main_0012__6l | oracle_pde9_soft | 2304 | 2304 | 0.0001362 | 0.0191 | 0.03873 |
| part2_main_0012__6l | oracle_exact_hard | 2304 | 2304 | 0.0001351 | 0.01911 | 0.03878 |
| part2_main_0012__6l | oracle_exact_soft | 2304 | 2304 | 0.000135 | 0.01911 | 0.03878 |
| part2_main_0012__6l | early_fourier_hard | 2304 | 2304 | 0.0001362 | 0.019 | 0.03863 |
| part2_main_0012__6l | early_fourier_soft | 2304 | 2304 | 0.0001361 | 0.019 | 0.03863 |
| part2_main_0012__6l | early_pde9_hard | 2304 | 2304 | 0.000137 | 0.01901 | 0.03851 |
| part2_main_0012__6l | early_pde9_soft | 2304 | 2304 | 0.0001369 | 0.019 | 0.03851 |
| part2_main_0012__6l | early_exact_hard | 2304 | 2304 | 0.0001371 | 0.01901 | 0.03853 |
| part2_main_0012__6l | early_exact_soft | 2304 | 2304 | 0.000137 | 0.01901 | 0.03853 |
| va1_hold_011__full10 | oracle_fourier_hard | 2304 | 2304 | 5.91e-05 | 0.006953 | 0.01388 |
| va1_hold_011__full10 | oracle_fourier_soft | 2304 | 2304 | 5.906e-05 | 0.006952 | 0.01388 |
| va1_hold_011__full10 | oracle_pde9_hard | 2304 | 2304 | 5.878e-05 | 0.00698 | 0.01387 |
| va1_hold_011__full10 | oracle_pde9_soft | 2304 | 2304 | 5.875e-05 | 0.006977 | 0.01387 |
| va1_hold_011__full10 | oracle_exact_hard | 2304 | 2304 | 5.829e-05 | 0.006987 | 0.01387 |
| va1_hold_011__full10 | oracle_exact_soft | 2304 | 2304 | 5.828e-05 | 0.006986 | 0.01387 |
| va1_hold_011__full10 | early_fourier_hard | 2304 | 2304 | 5.91e-05 | 0.006953 | 0.01388 |
| va1_hold_011__full10 | early_fourier_soft | 2304 | 2304 | 5.906e-05 | 0.006952 | 0.01388 |
| va1_hold_011__full10 | early_pde9_hard | 2304 | 2304 | 5.922e-05 | 0.006937 | 0.01386 |
| va1_hold_011__full10 | early_pde9_soft | 2304 | 2304 | 5.918e-05 | 0.006936 | 0.01386 |
| va1_hold_011__full10 | early_exact_hard | 2304 | 2304 | 5.923e-05 | 0.006943 | 0.01386 |
| va1_hold_011__full10 | early_exact_soft | 2304 | 2304 | 5.919e-05 | 0.006942 | 0.01386 |

## 表 4　小中网格逐臂终点

已完成且资格合格的同机在线路线。离线独立重解及评分另计。全图 L2 为观测中位数。分组置信区间在随后的主比较里按独立物体配对。

| 队列 | 方法 | 合格观测 | 实物／材料 | 全图 L2 | 内部 L2 | IoU | HQ | L2>1.5 | 训练残差 | 留源 | 留收 | 选点实付 s | 整路线实付 s | FFT 中位数 | LU 中位数 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| austria | fourier_hard | 6 | 1 | 0.8638 | 0.8576 | 0 | 0 | 0 | 0.8752 | — | — | 3.484 | 3.607 | 1.93e+04 | 9 |
| austria | pde_hard | 6 | 1 | 1.103 | 1 | 0.03212 | 0 | 1 | 0.8341 | — | — | 2.341 | 3.871 | 1.836e+04 | 12 |
| austria | fourier_soft | 6 | 1 | 0.8643 | 0.8581 | 0 | 0 | 0 | 0.8759 | — | — | 4.194 | 4.359 | 2.56e+04 | 10 |
| austria | pde_soft | 6 | 1 | 1.216 | 0.9813 | 0.02567 | 0 | 1 | 0.8289 | — | — | 4.124 | 4.902 | 2.024e+04 | 13 |
| austria | classic_hard | 6 | 1 | 0.59 | 0.4378 | 0.552 | 2 | 0 | 0.5632 | — | — | 4.936 | 5.218 | 3.33e+04 | 9 |
| austria | nie_native | 6 | 1 | 0.6007 | 0.441 | 0.5277 | 1 | 0 | 0.5292 | — | — | 4.818 | 4.818 | 3.33e+04 | 9 |
| austria | som | 6 | 1 | 0.9227 | 0.9134 | 0.08212 | 0 | 0 | 0.6187 | — | — | 3.916 | 3.924 | 2.2e+04 | 9 |
| austria | dbim | 6 | 1 | 0.9808 | 0.9675 | 0.05085 | 0 | 0 | 0.6331 | — | — | 31.16 | 31.22 | 1.568e+05 | 48 |
| part1 | fourier_hard | 60 | 20 | 0.9608 | 0.9502 | 0 | 0 | 1 | 0.8919 | — | — | 15.82 | 30.32 | 2.85e+04 | 5.5 |
| part1 | pde_hard | 60 | 20 | 1 | 0.9818 | 0.009152 | 0 | 8 | 0.8855 | — | — | 11.02 | 37.06 | 1.88e+04 | 9 |
| part1 | fourier_soft | 60 | 20 | 0.9743 | 0.964 | 0 | 0 | 2 | 0.8924 | — | — | 12.47 | 39.89 | 2.944e+04 | 6 |
| part1 | pde_soft | 60 | 20 | 1 | 0.9944 | 0.0008787 | 0 | 5 | 0.8676 | — | — | 12.88 | 42.4 | 2.14e+04 | 6.5 |
| part1 | classic_hard | 60 | 20 | 0.823 | 0.7829 | 0.002951 | 0 | 3 | 0.6525 | — | — | 33.18 | 38.92 | 3.33e+04 | 4.5 |
| part1 | nie_native | 60 | 20 | 0.8268 | 0.7878 | 0.001129 | 0 | 3 | 0.6509 | — | — | 26.98 | 27.94 | 3.33e+04 | 4.5 |
| part1 | som | 60 | 20 | 0.9433 | 0.9389 | 0.0102 | 0 | 0 | 0.6083 | — | — | 16.02 | 16.02 | 2.2e+04 | 9 |
| part1 | dbim | 60 | 20 | 0.9608 | 0.9544 | 0.01315 | 0 | 0 | 0.6934 | — | — | 74.55 | 76.22 | 6.174e+04 | 20 |
| historical | fourier_hard | 120 | 96 | 0.7397 | 0.5885 | 0.1791 | 12 | 18 | 0.7471 | — | — | 1.821 | 2.164 | 1.281e+04 | 10 |
| historical | pde_hard | 120 | 96 | 1.341 | 0.7331 | 0.1672 | 8 | 47 | 0.7537 | — | — | 1.878 | 2.124 | 1.002e+04 | 13 |
| historical | fourier_soft | 120 | 96 | 0.8576 | 0.6386 | 0.1816 | 9 | 16 | 0.7758 | — | — | 2.173 | 2.474 | 1.643e+04 | 9 |
| historical | pde_soft | 120 | 96 | 1.232 | 0.7657 | 0.174 | 6 | 43 | 0.7452 | — | — | 2.268 | 2.414 | 1.1e+04 | 12 |
| historical | classic_hard | 120 | 96 | 0.8013 | 0.5411 | 0.4356 | 30 | 18 | 0.5371 | — | — | 1.908 | 1.982 | 1.665e+04 | 9 |
| historical | nie_native | 120 | 96 | 0.9033 | 0.5752 | 0.4265 | 30 | 21 | 0.3638 | — | — | 1.444 | 1.474 | 1.665e+04 | 10 |
| historical | som | 120 | 96 | 0.951 | 0.9262 | 0.1589 | 13 | 0 | 0.6089 | — | — | 1.594 | 1.601 | 1.1e+04 | 10 |
| historical | dbim | 120 | 96 | 0.9963 | 0.9756 | 0.0828 | 9 | 0 | 0.61 | — | — | 11.16 | 11.16 | 8.051e+04 | 49 |
| fresnel | fourier_hard | 22 | 5 | — | — | — | 0 | 0 | 0.9714 | 1 | 1 | 30.63 | 32.34 | 2.728e+04 | 4 |
| fresnel | pde_hard | 22 | 5 | — | — | — | 0 | 0 | 1 | 1 | 1 | 0.1187 | 47.76 | 3.247e+04 | 11 |
| fresnel | fourier_soft | 22 | 5 | — | — | — | 0 | 0 | 0.9276 | 0.994 | 0.971 | 32.1 | 32.61 | 2.83e+04 | 5 |
| fresnel | pde_soft | 22 | 5 | — | — | — | 0 | 0 | 0.9881 | 1 | 0.9955 | 2.186 | 41.71 | 3.147e+04 | 9 |
| fresnel | classic_hard | 22 | 5 | — | — | — | 0 | 0 | 0.3936 | 0.98 | 0.9492 | 12.48 | 12.49 | 1.237e+04 | 3 |
| fresnel | nie_native | 22 | 5 | — | — | — | 0 | 0 | 0.5931 | 0.9854 | 0.9685 | 10.86 | 10.86 | 1.137e+04 | 0 |
| fresnel | som | 22 | 5 | — | — | — | 0 | 0 | 0.5281 | 0.8729 | 0.8128 | 11.45 | 11.46 | 6823 | 8.5 |
| fresnel | dbim | 22 | 5 | — | — | — | 0 | 0 | 0.1393 | 0.789 | 0.5198 | 34.97 | 34.97 | 5.556e+04 | 48 |

## 表 5　两种严格共同前缀与物体 Bootstrap

| 队列 | 共同前缀 | 比较口径 | 配对 | 指标 | 观测 | 物体 | PDE−Fourier | 95% 下限 | 95% 上限 |
|---|---|---|---|---|---|---|---|---|---|
| austria | common_updates | all_arms | pde_hard:fourier_hard | int_l2 | 6 | 1 | 1.11e-15 | — | — |
| austria | common_updates | all_arms | pde_hard:fourier_hard | iou | 6 | 1 | 0 | — | — |
| austria | common_updates | all_arms | pde_hard:fourier_hard | rel_l2 | 6 | 1 | 5.181e-16 | — | — |
| austria | common_updates | all_arms | pde_hard:fourier_hard | train_res | 6 | 1 | 2.998e-15 | — | — |
| austria | common_wall | all_arms | pde_hard:fourier_hard | int_l2 | 6 | 1 | 0.1495 | — | — |
| austria | common_wall | all_arms | pde_hard:fourier_hard | iou | 6 | 1 | 0.02461 | — | — |
| austria | common_wall | all_arms | pde_hard:fourier_hard | rel_l2 | 6 | 1 | 0.2824 | — | — |
| austria | common_wall | all_arms | pde_hard:fourier_hard | train_res | 6 | 1 | 0.002298 | — | — |
| austria | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 6 | 1 | 0.232 | — | — |
| austria | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 6 | 1 | -0.005898 | — | — |
| austria | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 6 | 1 | 0.3248 | — | — |
| austria | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 6 | 1 | -0.004414 | — | — |
| austria | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 6 | 1 | 0.2224 | — | — |
| austria | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 6 | 1 | -0.009813 | — | — |
| austria | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 6 | 1 | 0.3162 | — | — |
| austria | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 6 | 1 | 0.01015 | — | — |
| austria | common_updates | all_arms | pde_soft:fourier_soft | int_l2 | 6 | 1 | 0 | — | — |
| austria | common_updates | all_arms | pde_soft:fourier_soft | iou | 6 | 1 | 0 | — | — |
| austria | common_updates | all_arms | pde_soft:fourier_soft | rel_l2 | 6 | 1 | -1.813e-15 | — | — |
| austria | common_updates | all_arms | pde_soft:fourier_soft | train_res | 6 | 1 | 8.697e-16 | — | — |
| austria | common_wall | all_arms | pde_soft:fourier_soft | int_l2 | 6 | 1 | 0.008915 | — | — |
| austria | common_wall | all_arms | pde_soft:fourier_soft | iou | 6 | 1 | 0.01131 | — | — |
| austria | common_wall | all_arms | pde_soft:fourier_soft | rel_l2 | 6 | 1 | 0.2601 | — | — |
| austria | common_wall | all_arms | pde_soft:fourier_soft | train_res | 6 | 1 | -0.01385 | — | — |
| austria | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 6 | 1 | 0.1822 | — | — |
| austria | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 6 | 1 | -0.004619 | — | — |
| austria | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 6 | 1 | 0.4705 | — | — |
| austria | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 6 | 1 | -0.03125 | — | — |
| austria | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 6 | 1 | 0.1932 | — | — |
| austria | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 6 | 1 | -0.002982 | — | — |
| austria | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 6 | 1 | 0.4823 | — | — |
| austria | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 6 | 1 | -0.02952 | — | — |
| part1 | common_updates | all_arms | pde_hard:fourier_hard | int_l2 | 60 | 20 | 0.000116 | -3.977e-05 | 0.0003879 |
| part1 | common_updates | all_arms | pde_hard:fourier_hard | iou | 60 | 20 | 0 | 0 | 0 |
| part1 | common_updates | all_arms | pde_hard:fourier_hard | rel_l2 | 60 | 20 | 0.0001153 | -3.931e-05 | 0.0003854 |
| part1 | common_updates | all_arms | pde_hard:fourier_hard | train_res | 60 | 20 | 0.0008868 | -0.0002177 | 0.002878 |
| part1 | common_wall | all_arms | pde_hard:fourier_hard | int_l2 | 60 | 20 | 0.02062 | -0.002368 | 0.04399 |
| part1 | common_wall | all_arms | pde_hard:fourier_hard | iou | 60 | 20 | 0.008999 | 0.003308 | 0.01559 |
| part1 | common_wall | all_arms | pde_hard:fourier_hard | rel_l2 | 60 | 20 | 0.07374 | -0.002116 | 0.1615 |
| part1 | common_wall | all_arms | pde_hard:fourier_hard | train_res | 60 | 20 | -0.02919 | -0.04276 | -0.0162 |
| part1 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 60 | 20 | 0.1446 | 0.05893 | 0.2636 |
| part1 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 60 | 20 | -0.01735 | -0.06033 | 0.01614 |
| part1 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 60 | 20 | 0.2942 | 0.1436 | 0.4833 |
| part1 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 60 | 20 | -0.02449 | -0.04888 | -0.001397 |
| part1 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 60 | 20 | 0.1319 | 0.05241 | 0.2445 |
| part1 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 60 | 20 | -0.007614 | -0.04559 | 0.02249 |
| part1 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 60 | 20 | 0.2748 | 0.1252 | 0.4587 |
| part1 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 60 | 20 | -0.02171 | -0.05003 | 0.003886 |
| part1 | common_updates | all_arms | pde_soft:fourier_soft | int_l2 | 60 | 20 | -1.518e-14 | -4.527e-14 | 1.129e-16 |
| part1 | common_updates | all_arms | pde_soft:fourier_soft | iou | 60 | 20 | 0 | 0 | 0 |
| part1 | common_updates | all_arms | pde_soft:fourier_soft | rel_l2 | 60 | 20 | -1.503e-14 | -4.619e-14 | 1.095e-15 |
| part1 | common_updates | all_arms | pde_soft:fourier_soft | train_res | 60 | 20 | 6.177e-13 | -9.437e-16 | 1.854e-12 |
| part1 | common_wall | all_arms | pde_soft:fourier_soft | int_l2 | 60 | 20 | 0.009497 | -0.01484 | 0.03707 |
| part1 | common_wall | all_arms | pde_soft:fourier_soft | iou | 60 | 20 | 0.003344 | -0.0006381 | 0.008208 |
| part1 | common_wall | all_arms | pde_soft:fourier_soft | rel_l2 | 60 | 20 | 0.03806 | -0.0277 | 0.1113 |
| part1 | common_wall | all_arms | pde_soft:fourier_soft | train_res | 60 | 20 | -0.02268 | -0.04029 | -0.006986 |
| part1 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 60 | 20 | 0.07346 | 0.03428 | 0.1215 |
| part1 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 60 | 20 | -0.008056 | -0.03602 | 0.01199 |
| part1 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 60 | 20 | 0.1541 | 0.07265 | 0.2437 |
| part1 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 60 | 20 | -0.02423 | -0.04264 | -0.007474 |
| part1 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 60 | 20 | 0.0687 | 0.03274 | 0.1123 |
| part1 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 60 | 20 | -0.01 | -0.03775 | 0.009275 |
| part1 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 60 | 20 | 0.1311 | 0.06345 | 0.2089 |
| part1 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 60 | 20 | -0.01963 | -0.03973 | -0.0009327 |
| historical | common_updates | all_arms | pde_hard:fourier_hard | int_l2 | 120 | 96 | 0.00791 | -0.009173 | 0.02378 |
| historical | common_updates | all_arms | pde_hard:fourier_hard | iou | 120 | 96 | 0.0005803 | -0.01723 | 0.02108 |
| historical | common_updates | all_arms | pde_hard:fourier_hard | rel_l2 | 120 | 96 | 0.05053 | 0.006038 | 0.09378 |
| historical | common_updates | all_arms | pde_hard:fourier_hard | train_res | 120 | 96 | 0.03183 | 0.01699 | 0.04767 |
| r13 | common_updates | all_arms | pde_hard:fourier_hard | int_l2 | 48 | 48 | 0.01014 | -0.01413 | 0.03233 |
| r13 | common_updates | all_arms | pde_hard:fourier_hard | iou | 48 | 48 | 0.005353 | -0.02355 | 0.03895 |
| r13 | common_updates | all_arms | pde_hard:fourier_hard | rel_l2 | 48 | 48 | 0.03994 | -0.02773 | 0.09113 |
| r13 | common_updates | all_arms | pde_hard:fourier_hard | train_res | 48 | 48 | 0.03997 | 0.01691 | 0.06534 |
| r14 | common_updates | all_arms | pde_hard:fourier_hard | int_l2 | 24 | 24 | 0.01163 | -0.03704 | 0.05259 |
| r14 | common_updates | all_arms | pde_hard:fourier_hard | iou | 24 | 24 | -0.008386 | -0.04734 | 0.03794 |
| r14 | common_updates | all_arms | pde_hard:fourier_hard | rel_l2 | 24 | 24 | 0.1225 | 0.00393 | 0.2502 |
| r14 | common_updates | all_arms | pde_hard:fourier_hard | train_res | 24 | 24 | 0.04766 | 0.01386 | 0.08278 |
| srap | common_updates | all_arms | pde_hard:fourier_hard | int_l2 | 48 | 24 | -0.000272 | -0.000816 | 8.176e-15 |
| srap | common_updates | all_arms | pde_hard:fourier_hard | iou | 48 | 24 | 0 | 0 | 0 |
| srap | common_updates | all_arms | pde_hard:fourier_hard | rel_l2 | 48 | 24 | -0.0002525 | -0.0007575 | 5.455e-14 |
| srap | common_updates | all_arms | pde_hard:fourier_hard | train_res | 48 | 24 | -0.0002654 | -0.0007961 | 7.422e-15 |
| historical | common_wall | all_arms | pde_hard:fourier_hard | int_l2 | 120 | 96 | 0.0469 | 0.006873 | 0.085 |
| historical | common_wall | all_arms | pde_hard:fourier_hard | iou | 120 | 96 | -0.007886 | -0.03815 | 0.02392 |
| historical | common_wall | all_arms | pde_hard:fourier_hard | rel_l2 | 120 | 96 | 0.2863 | 0.1957 | 0.3752 |
| historical | common_wall | all_arms | pde_hard:fourier_hard | train_res | 120 | 96 | 0.02215 | -0.007066 | 0.05363 |
| r13 | common_wall | all_arms | pde_hard:fourier_hard | int_l2 | 48 | 48 | 0.0667 | 0.01686 | 0.1161 |
| r13 | common_wall | all_arms | pde_hard:fourier_hard | iou | 48 | 48 | -0.01018 | -0.05365 | 0.0359 |
| r13 | common_wall | all_arms | pde_hard:fourier_hard | rel_l2 | 48 | 48 | 0.2257 | 0.1436 | 0.3148 |
| r13 | common_wall | all_arms | pde_hard:fourier_hard | train_res | 48 | 48 | 0.03552 | -0.01155 | 0.08454 |
| r14 | common_wall | all_arms | pde_hard:fourier_hard | int_l2 | 24 | 24 | 0.07064 | -0.02011 | 0.1628 |
| r14 | common_wall | all_arms | pde_hard:fourier_hard | iou | 24 | 24 | -0.04333 | -0.1247 | 0.03615 |
| r14 | common_wall | all_arms | pde_hard:fourier_hard | rel_l2 | 24 | 24 | 0.303 | 0.1696 | 0.4592 |
| r14 | common_wall | all_arms | pde_hard:fourier_hard | train_res | 24 | 24 | 0.05797 | -0.002445 | 0.1215 |
| srap | common_wall | all_arms | pde_hard:fourier_hard | int_l2 | 48 | 24 | -0.01642 | -0.1061 | 0.04348 |
| srap | common_wall | all_arms | pde_hard:fourier_hard | iou | 48 | 24 | 0.03216 | 0.009497 | 0.05565 |
| srap | common_wall | all_arms | pde_hard:fourier_hard | rel_l2 | 48 | 24 | 0.3909 | 0.1058 | 0.6576 |
| srap | common_wall | all_arms | pde_hard:fourier_hard | train_res | 48 | 24 | -0.04043 | -0.06484 | -0.0174 |
| historical | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 120 | 96 | 0.1367 | 0.09365 | 0.1776 |
| historical | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 120 | 96 | -0.04638 | -0.0741 | -0.01962 |
| historical | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 120 | 96 | 0.6044 | 0.4783 | 0.7332 |
| historical | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 120 | 96 | 0.0747 | 0.03107 | 0.1203 |
| r13 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 48 | 48 | 0.1686 | 0.1169 | 0.2198 |
| r13 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 48 | 48 | -0.08106 | -0.1251 | -0.03648 |
| r13 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 48 | 48 | 0.3783 | 0.2696 | 0.4847 |
| r13 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 48 | 48 | 0.1015 | 0.03066 | 0.1721 |
| r14 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 24 | 24 | 0.1291 | 0.06081 | 0.1992 |
| r14 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 24 | 24 | -0.07045 | -0.1086 | -0.03375 |
| r14 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 24 | 24 | 0.4705 | 0.2847 | 0.67 |
| r14 | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 24 | 24 | 0.1126 | 0.02358 | 0.2077 |
| srap | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 48 | 24 | 0.08033 | -0.02819 | 0.1816 |
| srap | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 48 | 24 | 0.04705 | 0.02329 | 0.07099 |
| srap | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 48 | 24 | 1.191 | 0.8466 | 1.485 |
| srap | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 48 | 24 | -0.01695 | -0.04403 | 0.0113 |
| historical | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 120 | 96 | 0.1256 | 0.08598 | 0.1626 |
| historical | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 120 | 96 | -0.04048 | -0.06758 | -0.01436 |
| historical | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 120 | 96 | 0.591 | 0.462 | 0.7206 |
| historical | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 120 | 96 | 0.05656 | 0.01314 | 0.1002 |
| r13 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 48 | 48 | 0.1608 | 0.1105 | 0.2119 |
| r13 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 48 | 48 | -0.07123 | -0.1163 | -0.0271 |
| r13 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 48 | 48 | 0.3668 | 0.2528 | 0.4746 |
| r13 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 48 | 48 | 0.08029 | 0.01145 | 0.1495 |
| r14 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 24 | 24 | 0.1268 | 0.06115 | 0.1952 |
| r14 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 24 | 24 | -0.06525 | -0.1025 | -0.03046 |
| r14 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 24 | 24 | 0.4631 | 0.2856 | 0.6539 |
| r14 | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 24 | 24 | 0.08835 | -3.26e-05 | 0.1849 |
| srap | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | int_l2 | 48 | 24 | 0.05412 | -0.04114 | 0.1158 |
| srap | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | iou | 48 | 24 | 0.04576 | 0.02204 | 0.07113 |
| srap | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | rel_l2 | 48 | 24 | 1.167 | 0.8075 | 1.479 |
| srap | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 48 | 24 | -0.02269 | -0.05585 | 0.01183 |
| historical | common_updates | all_arms | pde_soft:fourier_soft | int_l2 | 120 | 96 | 0.002127 | -0.01586 | 0.01881 |
| historical | common_updates | all_arms | pde_soft:fourier_soft | iou | 120 | 96 | -0.001074 | -0.01723 | 0.01618 |
| historical | common_updates | all_arms | pde_soft:fourier_soft | rel_l2 | 120 | 96 | -0.007745 | -0.05285 | 0.03519 |
| historical | common_updates | all_arms | pde_soft:fourier_soft | train_res | 120 | 96 | 0.002466 | -0.005225 | 0.009548 |
| r13 | common_updates | all_arms | pde_soft:fourier_soft | int_l2 | 48 | 48 | 0.004459 | -0.02963 | 0.03409 |
| r13 | common_updates | all_arms | pde_soft:fourier_soft | iou | 48 | 48 | 0.002663 | -0.02319 | 0.03218 |
| r13 | common_updates | all_arms | pde_soft:fourier_soft | rel_l2 | 48 | 48 | -0.04503 | -0.124 | 0.02048 |
| r13 | common_updates | all_arms | pde_soft:fourier_soft | train_res | 48 | 48 | 0.004673 | -0.006637 | 0.01574 |
| r14 | common_updates | all_arms | pde_soft:fourier_soft | int_l2 | 24 | 24 | -0.0004101 | -0.02855 | 0.02624 |
| r14 | common_updates | all_arms | pde_soft:fourier_soft | iou | 24 | 24 | -0.009624 | -0.04788 | 0.01834 |
| r14 | common_updates | all_arms | pde_soft:fourier_soft | rel_l2 | 24 | 24 | 0.05907 | -0.004838 | 0.1643 |
| r14 | common_updates | all_arms | pde_soft:fourier_soft | train_res | 24 | 24 | 0.0005201 | -0.02028 | 0.01581 |
| srap | common_updates | all_arms | pde_soft:fourier_soft | int_l2 | 48 | 24 | 3.331e-16 | -5.322e-15 | 4.277e-15 |
| srap | common_updates | all_arms | pde_soft:fourier_soft | iou | 48 | 24 | 0 | 0 | 0 |
| srap | common_updates | all_arms | pde_soft:fourier_soft | rel_l2 | 48 | 24 | 9.34e-14 | 3.932e-15 | 2.395e-13 |
| srap | common_updates | all_arms | pde_soft:fourier_soft | train_res | 48 | 24 | -7.242e-15 | -2.809e-14 | 9.918e-15 |
| historical | common_wall | all_arms | pde_soft:fourier_soft | int_l2 | 119 | 96 | 0.01491 | -0.02276 | 0.04968 |
| historical | common_wall | all_arms | pde_soft:fourier_soft | iou | 119 | 96 | 0.009493 | -0.01254 | 0.03291 |
| historical | common_wall | all_arms | pde_soft:fourier_soft | rel_l2 | 119 | 96 | 0.1469 | 0.07942 | 0.2166 |
| historical | common_wall | all_arms | pde_soft:fourier_soft | train_res | 119 | 96 | 0.01475 | -0.006119 | 0.03658 |
| r13 | common_wall | all_arms | pde_soft:fourier_soft | int_l2 | 48 | 48 | 0.03516 | -0.006968 | 0.08504 |
| r13 | common_wall | all_arms | pde_soft:fourier_soft | iou | 48 | 48 | 0.01319 | -0.02167 | 0.05295 |
| r13 | common_wall | all_arms | pde_soft:fourier_soft | rel_l2 | 48 | 48 | 0.1959 | 0.1213 | 0.2845 |
| r13 | common_wall | all_arms | pde_soft:fourier_soft | train_res | 48 | 48 | 0.04103 | 0.004601 | 0.07896 |
| r14 | common_wall | all_arms | pde_soft:fourier_soft | int_l2 | 24 | 24 | 0.03933 | -0.0187 | 0.09369 |
| r14 | common_wall | all_arms | pde_soft:fourier_soft | iou | 24 | 24 | -0.01243 | -0.05655 | 0.031 |
| r14 | common_wall | all_arms | pde_soft:fourier_soft | rel_l2 | 24 | 24 | 0.123 | 0.03291 | 0.2168 |
| r14 | common_wall | all_arms | pde_soft:fourier_soft | train_res | 24 | 24 | 0.01339 | -0.01233 | 0.03918 |
| srap | common_wall | all_arms | pde_soft:fourier_soft | int_l2 | 47 | 24 | -0.05002 | -0.1526 | 0.02064 |
| srap | common_wall | all_arms | pde_soft:fourier_soft | iou | 47 | 24 | 0.02402 | 0.008551 | 0.03882 |
| srap | common_wall | all_arms | pde_soft:fourier_soft | rel_l2 | 47 | 24 | 0.07261 | -0.1353 | 0.2577 |
| srap | common_wall | all_arms | pde_soft:fourier_soft | train_res | 47 | 24 | -0.03644 | -0.05861 | -0.01253 |
| historical | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 120 | 96 | 0.107 | 0.07717 | 0.1409 |
| historical | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 120 | 96 | -0.02493 | -0.05212 | -0.0003179 |
| historical | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 120 | 96 | 0.3568 | 0.2881 | 0.4309 |
| historical | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 120 | 96 | 0.02975 | -0.007665 | 0.06831 |
| r13 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 48 | 48 | 0.1123 | 0.06843 | 0.1651 |
| r13 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 48 | 48 | -0.05373 | -0.0922 | -0.01669 |
| r13 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 48 | 48 | 0.2737 | 0.1897 | 0.3738 |
| r13 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 48 | 48 | 0.05753 | -0.006253 | 0.1223 |
| r14 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 24 | 24 | 0.1153 | 0.05817 | 0.1805 |
| r14 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 24 | 24 | -0.05851 | -0.1155 | -0.0132 |
| r14 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 24 | 24 | 0.2939 | 0.1673 | 0.4358 |
| r14 | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 24 | 24 | 0.06226 | -0.003286 | 0.1328 |
| srap | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 48 | 24 | 0.08825 | 0.03719 | 0.1414 |
| srap | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 48 | 24 | 0.06626 | 0.04314 | 0.09369 |
| srap | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 48 | 24 | 0.5861 | 0.4345 | 0.7337 |
| srap | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 48 | 24 | -0.05834 | -0.07648 | -0.04082 |
| historical | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 120 | 96 | 0.09462 | 0.06441 | 0.1284 |
| historical | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 120 | 96 | -0.01049 | -0.03224 | 0.01078 |
| historical | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 120 | 96 | 0.356 | 0.2834 | 0.4343 |
| historical | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 120 | 96 | 0.01381 | -0.02194 | 0.05086 |
| r13 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 48 | 48 | 0.09553 | 0.05006 | 0.1518 |
| r13 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 48 | 48 | -0.03873 | -0.07208 | -0.005999 |
| r13 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 48 | 48 | 0.2798 | 0.1944 | 0.3813 |
| r13 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 48 | 48 | 0.04479 | -0.02003 | 0.1092 |
| r14 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 24 | 24 | 0.09614 | 0.04426 | 0.1542 |
| r14 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 24 | 24 | -0.02923 | -0.06247 | 0.0003165 |
| r14 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 24 | 24 | 0.2712 | 0.1441 | 0.4144 |
| r14 | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 24 | 24 | 0.02739 | -0.02883 | 0.08879 |
| srap | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | int_l2 | 48 | 24 | 0.0913 | 0.04114 | 0.145 |
| srap | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | iou | 48 | 24 | 0.06473 | 0.04266 | 0.09042 |
| srap | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | rel_l2 | 48 | 24 | 0.5933 | 0.4373 | 0.7519 |
| srap | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 48 | 24 | -0.06173 | -0.08189 | -0.04122 |
| 2001_balanced | common_updates | all_arms | pde_hard:fourier_hard | held_receiver_rel | 4 | 2 | 0 | 0 | 0 |
| 2001_balanced | common_updates | all_arms | pde_hard:fourier_hard | held_source_rel | 4 | 2 | 0 | 0 | 0 |
| 2001_balanced | common_updates | all_arms | pde_hard:fourier_hard | train_res | 4 | 2 | 0 | 0 | 0 |
| 2005_balanced | common_updates | all_arms | pde_hard:fourier_hard | held_receiver_rel | 12 | 3 | 0 | 0 | 0 |
| 2005_balanced | common_updates | all_arms | pde_hard:fourier_hard | held_source_rel | 12 | 3 | 0 | 0 | 0 |
| 2005_balanced | common_updates | all_arms | pde_hard:fourier_hard | train_res | 12 | 3 | 0 | 0 | 0 |
| 2005_original | common_updates | all_arms | pde_hard:fourier_hard | held_source_rel | 6 | 3 | -0.1467 | -0.4402 | 0 |
| 2005_original | common_updates | all_arms | pde_hard:fourier_hard | train_res | 6 | 3 | 0.003031 | 0 | 0.009094 |
| fresnel | common_updates | all_arms | pde_hard:fourier_hard | held_receiver_rel | 16 | 5 | 0 | 0 | 0 |
| fresnel | common_updates | all_arms | pde_hard:fourier_hard | held_source_rel | 22 | 5 | -0.02935 | -0.08804 | 0 |
| fresnel | common_updates | all_arms | pde_hard:fourier_hard | train_res | 22 | 5 | 0.0006063 | 0 | 0.001819 |
| 2001_balanced | common_wall | all_arms | pde_hard:fourier_hard | held_receiver_rel | 4 | 2 | 0 | 0 | 0 |
| 2001_balanced | common_wall | all_arms | pde_hard:fourier_hard | held_source_rel | 4 | 2 | 0 | 0 | 0 |
| 2001_balanced | common_wall | all_arms | pde_hard:fourier_hard | train_res | 4 | 2 | 0 | 0 | 0 |
| 2005_balanced | common_wall | all_arms | pde_hard:fourier_hard | held_receiver_rel | 12 | 3 | 0.005392 | 0 | 0.01617 |
| 2005_balanced | common_wall | all_arms | pde_hard:fourier_hard | held_source_rel | 12 | 3 | 0.002118 | 0 | 0.006353 |
| 2005_balanced | common_wall | all_arms | pde_hard:fourier_hard | train_res | 12 | 3 | -0.002749 | -0.008248 | 0 |
| 2005_original | common_wall | all_arms | pde_hard:fourier_hard | held_source_rel | 6 | 3 | 0 | 0 | 0 |
| 2005_original | common_wall | all_arms | pde_hard:fourier_hard | train_res | 6 | 3 | 0 | 0 | 0 |
| fresnel | common_wall | all_arms | pde_hard:fourier_hard | held_receiver_rel | 16 | 5 | 0.003235 | 0 | 0.009705 |
| fresnel | common_wall | all_arms | pde_hard:fourier_hard | held_source_rel | 22 | 5 | 0.0008471 | 0 | 0.002541 |
| fresnel | common_wall | all_arms | pde_hard:fourier_hard | train_res | 22 | 5 | -0.0011 | -0.003299 | 0 |
| 2001_balanced | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | held_receiver_rel | 4 | 2 | 0 | 0 | 0 |
| 2001_balanced | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | held_source_rel | 4 | 2 | 0 | 0 | 0 |
| 2001_balanced | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 4 | 2 | 0 | 0 | 0 |
| 2005_balanced | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | held_receiver_rel | 12 | 3 | 0.03439 | -0.0117 | 0.08524 |
| 2005_balanced | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | held_source_rel | 12 | 3 | 0.01787 | -0.001445 | 0.03178 |
| 2005_balanced | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 12 | 3 | 0.007237 | -0.04044 | 0.07154 |
| 2005_original | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | held_source_rel | 6 | 3 | -0.04113 | -0.1472 | 0.02527 |
| 2005_original | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 6 | 3 | 0.09162 | 0.0002587 | 0.2343 |
| fresnel | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | held_receiver_rel | 16 | 5 | 0.02063 | -0.004681 | 0.05473 |
| fresnel | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | held_source_rel | 22 | 5 | -0.001078 | -0.01674 | 0.01408 |
| fresnel | common_updates | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 22 | 5 | 0.02122 | -0.01469 | 0.07547 |
| 2001_balanced | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | held_receiver_rel | 4 | 2 | 0 | 0 | 0 |
| 2001_balanced | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | held_source_rel | 4 | 2 | 0 | 0 | 0 |
| 2001_balanced | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 4 | 2 | 0 | 0 | 0 |
| 2005_balanced | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | held_receiver_rel | 12 | 3 | 0.02826 | -0.004294 | 0.08524 |
| 2005_balanced | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | held_source_rel | 12 | 3 | 0.01491 | -0.0008017 | 0.03178 |
| 2005_balanced | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 12 | 3 | 0.02708 | -0.02509 | 0.07154 |
| 2005_original | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | held_source_rel | 6 | 3 | -0.04113 | -0.1472 | 0.02527 |
| 2005_original | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 6 | 3 | 0.09162 | 0.0002587 | 0.2343 |
| fresnel | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | held_receiver_rel | 16 | 5 | 0.01695 | -0.001813 | 0.05115 |
| fresnel | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | held_source_rel | 22 | 5 | -0.002262 | -0.01674 | 0.01035 |
| fresnel | common_wall | pde_hard:fourier_hard | pde_hard:fourier_hard | train_res | 22 | 5 | 0.02915 | -0.006655 | 0.07947 |
| 2001_balanced | common_updates | all_arms | pde_soft:fourier_soft | held_receiver_rel | 4 | 2 | 1.045e-08 | 2.215e-10 | 2.068e-08 |
| 2001_balanced | common_updates | all_arms | pde_soft:fourier_soft | held_source_rel | 4 | 2 | 1.011e-08 | 3.061e-10 | 1.992e-08 |
| 2001_balanced | common_updates | all_arms | pde_soft:fourier_soft | train_res | 4 | 2 | 8.166e-09 | -7.553e-10 | 1.709e-08 |
| 2005_balanced | common_updates | all_arms | pde_soft:fourier_soft | held_receiver_rel | 12 | 3 | 0 | 0 | 0 |
| 2005_balanced | common_updates | all_arms | pde_soft:fourier_soft | held_source_rel | 12 | 3 | 0 | 0 | 0 |
| 2005_balanced | common_updates | all_arms | pde_soft:fourier_soft | train_res | 12 | 3 | 0 | 0 | 0 |
| 2005_original | common_updates | all_arms | pde_soft:fourier_soft | held_source_rel | 6 | 3 | 0 | 0 | 0 |
| 2005_original | common_updates | all_arms | pde_soft:fourier_soft | train_res | 6 | 3 | 0 | 0 | 0 |
| fresnel | common_updates | all_arms | pde_soft:fourier_soft | held_receiver_rel | 16 | 5 | 4.179e-09 | 0 | 1.245e-08 |
| fresnel | common_updates | all_arms | pde_soft:fourier_soft | held_source_rel | 22 | 5 | 4.045e-09 | 0 | 1.201e-08 |
| fresnel | common_updates | all_arms | pde_soft:fourier_soft | train_res | 22 | 5 | 3.266e-09 | -4.532e-10 | 1.025e-08 |
| 2001_balanced | common_wall | all_arms | pde_soft:fourier_soft | held_receiver_rel | 4 | 2 | 0.002 | -0.0163 | 0.0203 |
| 2001_balanced | common_wall | all_arms | pde_soft:fourier_soft | held_source_rel | 4 | 2 | -0.007146 | -0.02522 | 0.01092 |
| 2001_balanced | common_wall | all_arms | pde_soft:fourier_soft | train_res | 4 | 2 | 0.008345 | -0.02757 | 0.04426 |
| 2005_balanced | common_wall | all_arms | pde_soft:fourier_soft | held_receiver_rel | 12 | 3 | 0.001005 | -0.001134 | 0.004148 |
| 2005_balanced | common_wall | all_arms | pde_soft:fourier_soft | held_source_rel | 12 | 3 | 0.001096 | 0 | 0.002615 |
| 2005_balanced | common_wall | all_arms | pde_soft:fourier_soft | train_res | 12 | 3 | -0.009682 | -0.01485 | 0 |
| 2005_original | common_wall | all_arms | pde_soft:fourier_soft | held_source_rel | 6 | 3 | 0 | 0 | 0 |
| 2005_original | common_wall | all_arms | pde_soft:fourier_soft | train_res | 6 | 3 | 0 | 0 | 0 |
| fresnel | common_wall | all_arms | pde_soft:fourier_soft | held_receiver_rel | 16 | 5 | 0.001403 | -0.00898 | 0.01218 |
| fresnel | common_wall | all_arms | pde_soft:fourier_soft | held_source_rel | 22 | 5 | -0.00242 | -0.01478 | 0.006644 |
| fresnel | common_wall | all_arms | pde_soft:fourier_soft | train_res | 22 | 5 | -0.000535 | -0.01852 | 0.02277 |
| 2001_balanced | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | held_receiver_rel | 4 | 2 | -0.05983 | -0.07009 | -0.04958 |
| 2001_balanced | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | held_source_rel | 4 | 2 | -0.04908 | -0.06265 | -0.03551 |
| 2001_balanced | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 4 | 2 | -0.03529 | -0.04964 | -0.02095 |
| 2005_balanced | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | held_receiver_rel | 12 | 3 | 0.01802 | -0.01442 | 0.05976 |
| 2005_balanced | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | held_source_rel | 12 | 3 | 0.01231 | 0.0004955 | 0.02301 |
| 2005_balanced | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 12 | 3 | 0.0008454 | -0.03353 | 0.03325 |
| 2005_original | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | held_source_rel | 6 | 3 | -0.04102 | -0.1473 | 0.02516 |
| 2005_original | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 6 | 3 | 0.09139 | 0.0001867 | 0.2338 |
| fresnel | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | held_receiver_rel | 16 | 5 | -0.01312 | -0.05075 | 0.02768 |
| fresnel | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | held_source_rel | 22 | 5 | -0.02291 | -0.04602 | 0.003307 |
| fresnel | common_updates | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 22 | 5 | 0.0045 | -0.03296 | 0.05319 |
| 2001_balanced | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | held_receiver_rel | 4 | 2 | -0.03884 | -0.0437 | -0.03398 |
| 2001_balanced | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | held_source_rel | 4 | 2 | -0.03002 | -0.03874 | -0.0213 |
| 2001_balanced | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 4 | 2 | -0.02199 | -0.02712 | -0.01685 |
| 2005_balanced | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | held_receiver_rel | 12 | 3 | 0.01564 | -0.01406 | 0.05312 |
| 2005_balanced | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | held_source_rel | 12 | 3 | 0.01245 | 0.0003935 | 0.02528 |
| 2005_balanced | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 12 | 3 | 0.01422 | -0.00055 | 0.03375 |
| 2005_original | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | held_source_rel | 6 | 3 | -0.04102 | -0.1473 | 0.02516 |
| 2005_original | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 6 | 3 | 0.09139 | 0.0001867 | 0.2338 |
| fresnel | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | held_receiver_rel | 16 | 5 | -0.006152 | -0.03388 | 0.02596 |
| fresnel | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | held_source_rel | 22 | 5 | -0.01523 | -0.03265 | 0.003243 |
| fresnel | common_wall | pde_soft:fourier_soft | pde_soft:fourier_soft | train_res | 22 | 5 | 0.01517 | -0.01765 | 0.06014 |

## 表 6　独立双精度计分覆盖

| 队列 | 计分槽位 | 资格 |
|---|---|---|
| austria | 312 | {'verified': 312} |
| part1 | 3120 | {'verified': 3120} |
| historical | 6240 | {'verified': 6237, 'no_paid_original_candidate': 3} |
| fresnel | 1144 | {'verified': 1144} |

