# 解析吸引盆复现

在 Inv_SLAM 项目根执行。首次需先运行资格步骤，才可启动主网格。命令使用本机的 Python 3.13 环境，主实验记录 NumPy 2.5.3、SciPy 1.18.1 和单 worker。作图需要 Matplotlib。复算覆盖同目录的相应输出，需保留首轮时先制作独立副本。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
gate0_dir=.artifacts/operator_fixedpoint_isp_20261202/basin
Gaussian/.venv_nn/bin/python "$gate0_dir/experiment.py" qualify
Gaussian/.venv_nn/bin/python "$gate0_dir/experiment.py" scan
Gaussian/.venv_nn/bin/python "$gate0_dir/figures.py"
Gaussian/.venv_nn/bin/python "$gate0_dir/native_equivalence.py"
Gaussian/.venv_nn/bin/python "$gate0_dir/extension.py"
```

`experiment.py` 支持 `--case slab` 或 `--case cylinder`。每件的 `observation.npz` 保存解析复观测、原 Green、接收算子、入射、材料区域、盒和真值。资格文件给连续参照、Jacobian、真值重启及远端重启。每件 `metrics.csv` 保存 169 个起点×4 臂的成本、选根、终点和前缀判读。`audits.npz` 的键为 `method_i_j`。每一行依次是审计完成墙钟秒、CPU 秒、原物理相对端口残差、两个区域的材料值。DBIM 的回溯拒绝候选也在时间序列中。 `continuum_endpoints.csv` 用独立解析正演复核候选与终点，并保存原物理盒投影梯度残差。

`methods.Green` 接收带块轴的 `G,R,inc,labels,upper`。单个普通密集算子令首轴为 1。实的非负材料区域在全部块与全部源之间共享。 `methods.run` 的方法为 `dbim`、`cie`、`cayley` 或 `rrr`，返回原物理审计序列和费用。原主实验使用零噪声半径及等式投影。实现后来支持同一接收算子跨源时的统一 Frobenius 球。含源独立通道掩码的数据需要对应物理投影器。
