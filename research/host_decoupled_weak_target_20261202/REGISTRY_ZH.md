# 本轮数据与算子登记

本轮登记按用户指示独立存放。观测和代码入口的相对路径以复现包根目录为准。原实验手册、父轮观测、既有分支与网页使用原路径。

| 本地登记号 | 完整观测 | 生成、用途与暴露史 |
| --- | --- | --- |
| `hdwt26_tm_replay` | `weak_dual`, `austria`, `strong_weak`, `closed_shell`, `open_cavity`, `graded_core` 各接 `__full` 与 `__half` | 原 `tm_scattering_pathology_20261202` 公开开发材料，逐字节继承训练文件。源、收和观察误差沿用父轮。两孔径在同材料内配对。 |
| `hdwt26_tm_host_only` | `strong_weak_null__full`, `strong_weak_null__half`, `closed_shell_null__full`, `closed_shell_null__half` | 本轮仅删除相应弱目标，独立 96² 重解。正反实验共用绝对 proper 复噪声。扩展对照由原两件材料相关构造。 |
| `hdwt26_debye_replay` | `closed_shell_debye__primary`, `closed_shell_debye__h50` | 原 `ld26_closed_shell__C` 的父研究 FDFD 6 频同格、跨格配对观测。在线只读原指定训练源接复场。 |
| `hdwt26_debye_host_only` | `closed_shell_debye_null__primary`, `closed_shell_debye_null__h50` | 本轮删除闭壳弱核、保持墙的 Debye 物性。在原父轮的两种 FDFD 格点分别重解并加相同绝对噪声。 |

| 算子登记号 | 可调用入口 | 合同 |
| --- | --- | --- |
| `hdwt26_tm_port_tangent` | `online.py` 与 `run_single.py` | 父轮 32² 的 exact discrete TM，当前材料在线分出宿主。白化、切秩、盒、Cauchy 与原频下降完整留痕。 |
| `hdwt26_debye_port_tangent` | `multifrequency.py` | 父轮六频 FDFD／复 PML，外域切除为精确 Schur，Debye 用原有双线性系数面。 |
| `hdwt26_paired_controls` | `data_replay.py` | 构造单频宿主空白、六频宿主空白并核对已存数据，两类文件的训练键与离线键物理隔离。 |
| `hdwt26_exact_score_and_replay` | `score_single.py`, `host_mechanism.py`, `score_multi.py` | 当前材料原频重解及独立端口评分。在固定历史材料和有限幅度宿主形变上评估条件切线。 |
| `hdwt26_independent_replay` | `review_fine.py`, `review_paths.py`, `review_multiband.py` | 独立活跃区密集细网正演、同一网格配对重解、独立嵌套最小二乘及端口导数核对。 |

[单频病理的登记](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/tm_scattering_pathology_20261202/) · [多频损耗研究的登记](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/multifrequency_loss_dispersion_20261202/)
