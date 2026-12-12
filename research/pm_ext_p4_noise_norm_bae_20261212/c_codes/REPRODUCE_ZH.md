# 码域的逐件复算

场景、种子、匿名化和阈值见 [冻结合同](FREEZE_ZH.md)。[一阶诊断](DIAGNOSTIC_ZH.md)另列。母本为 Zheng Huijie 的 v8 高分辨率合成数据，通过[原实验包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highres-3d-20261211)的 CPU 重放文件取得。工作区已保留母本时直接使用。以下命令从 Inv_SLAM 根执行。

```sh
C=research/pm_ext_p4_noise_norm_bae_20261212/c_codes
export PYTHON=Gaussian/.venv_nn/bin/python
export PM_CODE_PARENT=.artifacts/port_maxwell_highres_3d_benchmark_20261211
export PM_CODE_RUN=.artifacts/pm_ext_p4_noise_norm_bae_20261212/c_codes_replay
bash "$C/run.sh" full
```

- 用 Python 3.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。将 `PYTHON` 改为系统解释器也可以运行。母源码需要 `research/port_maxwell_highres_3d_benchmark_20261211/{contract,stages}.py` 与 `research/port_maxwell_parasitic_ceiling_break_20261209/{network,design}.py`。所有结果写入本节源码目录，逐件输入、状态与复波写入 `PM_CODE_RUN`。BLAS 和 OpenMP 限一线程。
- `full` 在新运行目录下用 `inject.py` 从母 `legal/` 的训练波和母 `vault/` 的离线生成网络构造故障副本，`check.py` 验复切线与 IRLS 梯度。在线 `invert.py` 只取该轮 `legal/`，不导入生成器和离线评分，标签与训练仅按匿名编号关联。预测以原子改名保存，所有匿名结果完成后写 `sealed.json`。进程中断后保持相同脚本与运行目录，使用 `bash "$C/run.sh" resume` 接续。
- 若已经取得完整重放包，则把 `PM_CODE_RUN` 指向包内 `c_codes` 所在目录，即包含 `legal`、`offline`、`predictions`、`checks.json` 和 `sealed.json` 的目录。运行 `bash "$C/run.sh" score`。此路径不读取母观测或母已拟合材料，仍要有母源码。未完成封存将拒绝评分。输出 CSV 是确定的数值，重跑求解时耗时和硬件舍入可变。
- `observations.csv` 给出匿名编号、母 ID、故障名和件名。同编号的 `legal/NNN.npz` 保存 `y` 与每实维 `sigma`。设计文件给定名义终止、空场、训练和独立新码。 `predictions/NNN.npz` 各字段的前两轴依次是频率和损失，顺序由 `common.py` 固定，后续轴中 `s` 为 16×16，`held` 为 24×4×4，`w` 为 24×10。 `offline/NNN.npz` 的 `delta`、`gamma_delta` 是受污染与正常条件之差，`held` 为正常未见码清洁波，`measured` 另带独立热噪声。
- `score_codes.py` 整批检查预测后从保存复波复算逐件成绩，`influence.py` 在离线真网络处做一阶传播。 `efficiency.py` 仅依赖冻结损失函数。 `plot_codes.py` 从摘要与理论效率生成矢量图，不重新拟合。按源码目录保存 CSV 与图是为了让相对链接直接可用。
