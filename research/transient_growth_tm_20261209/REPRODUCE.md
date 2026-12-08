# 复现和读取逐步状态

[实验主报告](TRANSIENT_GROWTH_REPORT_ZH.md) · [配对合同](PROTOCOL_ZH.md) · [原始数组和逐轮 JSON](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/transient-growth-tm-20261209)

工作目录为现有 `b1-probabilistic-maxwell-imaging` 的根。Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、PyTorch 2.14.0、Matplotlib。本轮在同一台 macOS arm64 工作站、单线程 CPU 执行，每批六臂并发。CPU FP64/complex128，96² 和 64² 波场随数据包提供。离线物理复算、自动微分诊断和存盘不计入 200 步基线在线时间。

先解包 `shared_diagnostics.zip` 与三档 `austria_*.zip` 到同一目录。以下 `art` 为解压目录。工作区执行时可设为 `.artifacts/transient_growth_tm_20261209`。`--geometry` 可重建缓存，比较原轨迹优先用已存 `dictionary.npz`，以保留 SVD 基方向。若需要从父研究重生成数据，先把[父研究原始证据](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tm-scattering-pathology-20261202)中的 `data/private/austria.npz` 放回父研究目录，执行 `observations.py`。在线只使用 `observations` 中的合法复波与几何。真值用于离线统计与诊断尺度。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=research/transient_growth_tm_20261209
art=.artifacts/transient_growth_tm_20261209

# 缺观测或需要重建时
python "$study/observations.py" "$art/observations"
python "$study/run.py" "$art" --geometry

for case in austria_c0p5 austria_c2 austria_c4; do
  for method in tsom cie; do
    python "$study/run.py" "$art" --case "$case" --method "$method"
    for phase in checkpoints targeted data; do
      python "$study/dynamics.py" "$art" --case "$case" --method "$method" --phase "$phase"
    done
  done
  python "$study/physical_reference.py" "$art" --case "$case" --endpoints
  python "$study/mechanism_controls.py" "$art" --case "$case"
done
python "$study/run.py" "$art" --case austria_c2 --method cie --damp 0.5 21 34
python "$study/summarize.py" "$art"
python "$study/diagnostic_results.py" "$art" "$study/figures"
```

`observations.py` 调用父研究 `fine.py` 的方脉冲 Galerkin FFT，使用 96² 收敛至各源原方程 3×10⁻¹¹。`update.py` 复用项目校审过的原生 Fourier TSOM/CIE 的非正交投影系数、逐源 PR+、材料盒和原闭式回读。与历史 `cie_tsom_baseline.py` 的 9 步双臂回放差异分别不超过 3.05×10⁻¹⁶ 和 1.78×10⁻¹⁵。在原轨迹上用自动微分伴随与中心差分同时核验切线。复现只需要本轮脚本与父研究 TM Green/细网实现，历史回放校验入口可传原实现单独运行。

每轨迹 `.npz` 保存 `x[k]`、`A[k]`、训练复波 `Y`、逐源实线步与 PR 记录 `update[k-1]`。清洁参考额外保存 `g[k]` 和 `p[k]`，可直接恢复完整历史。`.json` 保存原 Maxwell 残差、数据残差、材料误差和数学状态。由共享字典精确读第 k 步 J、E，以下 (U_d) 是确定接收左奇异向量，(U) 是实际 Fourier 优化空间的基。

```python
import numpy as np

with np.load("observations/dictionary.npz") as H, np.load("runs/austria_c2/cie/clean.npz") as z:
    k = 40
    d = (H["U_d"].conj().T @ z["Y"]) / H["sigma_d"][:, None]
    J = H["Vd"] @ d + H["U"] @ z["A"][k]
    E = H["B"] + H["GVd"] @ d + H["GU"] @ z["A"][k]
    x = z["x"][k]
```

共享频率几何构造 128 个 G 和 128 个 S 列，约 0.25 秒。每一步实际执行六次体内基乘、三次接收基乘，批宽 16。每一步的原 Green FFT 次数为零，缓存正是这些基的原 Green 作用。原始回执的 `native_fourier_dense_actions_per_step=6` 指体内基乘，汇总表分别列出体内和接收。各方法的状态重解另计。

`diagnostics/<case>/<method>/checkpoint_k.json` 含冻结与实轨迹乘积、投影奇异值、近似特征值与残差、所有微扰差分步长、投影源/终点和聚合时间。`directions_k.npz` 保存右/左方向和物理地图。`data.json` 保存整段测量切线、固定种子保留与丢弃接收分量，以及各误差注入时段的有符号分解。`physical/<case>.npz` 保存真材料物理切线谱、三组阻尼响应、原波预测及留出复波。`results_summary.csv` 逐行保存噪声种子、峰值、预算终点、尾窗判断、原残差和全时间记录入口。
