# 复现入口

在 Inv_SLAM 工作区保留本目录的相对位置。原始归档、各观测指纹、读取键、冻结数据切分与作者见[输入合同](INPUTS_ZH.md)和[输入登记](inputs_manifest.json)。所需科学 Python 模块为 NumPy、SciPy、Matplotlib、threadpoolctl。Mac 原环境为 Python 3.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。XINAN 为 Python 3.10.9、NumPy 2.2.6、SciPy 1.15.3，沿用本地库版本的纯 Python threadpoolctl。每进程固定 BLAS/FFT 默认单线程。单机复现允许各方法的墙钟不同，计费前缀按新运行实测值重算。

从本目录执行。若参考源码不在默认 Git worktree，将含冻结提交的仓库路径作为 setup_reproduction.sh 的参数。

```sh
bash setup_reproduction.sh
track_python=../../../Gaussian/.venv_nn/bin/python
"$track_python" -B inputs_model.py prepare-clean
"$track_python" -B verify_inputs.py
"$track_python" -B verify_math.py
"$track_python" -B verify_solver_wiring.py
"$track_python" -B audit_current_space.py
"$track_python" -B astra_material_spectra.py
"$track_python" -B astra_material_spectra.py --native-high
"$track_python" -B archive_ring_spectra.py
"$track_python" -B plot_complex_plane.py
"$track_python" -B run_study.py all --workers 6
"$track_python" -B run_archive_controls.py run --workers 3
"$track_python" -B score_study.py all
"$track_python" -B run_archive_controls.py score
"$track_python" -B make_figures.py all
"$track_python" -B audit_drift.py
"$track_python" -B compare_legacy.py
"$track_python" -B audit_physical_outputs.py
"$track_python" -B summarize_evidence.py
```

`all` 对 707 个唯一主轨迹逐个做原物理审计。630 条盆地含 7 条和长程共用的轨迹。附加的 18 条归档控制结果置于 `results/archive_runs`。每一条完成的工作留下 NPZ 与 JSON，重复运行以两文件都存在作为跳过依据。已有失败可用 `--retry-failed`。需要任意单组时用 `run_study.py long`、`basin` 或 `measured`，配 `--cases`、`--arms`、`--start` 精确定位。新输出用 `--output`，评分显式用 `--input`。评分器要求所选套件的所有预定运行先落盘。

`results/runs` 的 `materials`、`train_predictions` 是每次实际完成的原物理审计对应的材料和端口预测。每条 `trace` 带更新号、代理参数、原物理目标、前向方程残差、CPU、墙钟、按 RHS 算的 FFT/IFFT 和 LU 次数。长程及归档双环的 `material_path_float32` 为每步图像误差绘图压缩表示，选点和表格用 float64 的原材料。每次迭代的 `series` 字段名在回执内。留出预测只在评分期生成。

远端仅运行完整的合成案例组。`stage_remote.py` 产生含公共归档、算法与必要参考源码的 ZIP，无材料标签、无实测。保留原相对目录布局解压后，给 `run_study.py basin` 传入确切案例清单。两端保留成功与失败队列日志。评分时把远端已完成的预测及回执复制到本地 `results/runs` 后统一从封存数组算指标。
