# 解析分层吸引盆复现

从 Inv_SLAM 工作区执行。Python 3.13、NumPy 2.5.3 和 SciPy 1.18.1 用于数值实验，Matplotlib 3.11.1 用于作图。使用单进程与单 BLAS 线程。复现时可用 `--out` 指定新目录。参数、数据和判据见[冻结合同](FREEZE_ZH.md)。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
stage=.artifacts/isp_xudong_20261203/dir3_em_irwri_tv
ref=.artifacts/operator_fixedpoint_isp_20261202/basin
result="$stage/basin_reproduction"
python "$stage/basin_irwri_run.py" --reference-root "$ref" --out "$result"
python "$stage/basin_irwri_run.py" --reference-root "$ref" --out "$result" --extension
python "$stage/basin_irwri_figures.py" "$result"
```

`--reference-root` 指向上一轮解析盆目录。需含原 `analytic.py`、`methods.py` 和 `experiment.py`，以及平板和圆柱各自的 `observation.npz`、`qualification.json`、`metrics.csv`。可独立执行 `--verify-only` 跑资格验证。 `--case slab` 或 `--case cylinder` 可只运行一件标本。原实验公开在[解析标本研究入口](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/operator_fixedpoint_isp_20261202/basin/)。

每个对象目录含以下文件。

- `starts.npz` 保存 13×13 材料起点、盒、真值与体积权重。
- `qualification.json` 含连续物理复算、原真值方程残差、带显式乘子的 IR-WRI 固定点与 48 个凸材料子问题对照。
- `metrics.csv` 含逐起点的实际计时、原始末点、六个前缀选根、连续端口复算和逐区材料误差。CPU 前缀来自同一次以实际墙钟截止的轨迹。
- `audits.npz` 用 `arm_i_j` 标识原物理审计。每行依次是完成墙钟秒、完成 CPU 秒、归一化端口残差和两个材料参数。DBIM 每个实际全波回溯候选都入账。材料更新与审计次数在 IR-WRI 相同，DBIM 回溯可能在一次更新里产生多条审计。
- `defects.npz` 保存 IR-WRI 每步的迭代索引、归一化扩展波场端口残差、归一化源缺陷、归一化端口补偿、归一化源补偿。初始行记录真物理起点。
- `selected_ports.npz` 保存原复观测与每个 200 ms 前缀入池材料的原 Green 和独立连续复端口预测。键名与审计相同，长度为 2 的首轴依次对应两种正演。
- `summary.json` 报告各臂严格成功数、与 DBIM 配对的新成功与失去的成功、逐项费用和独立连续判据。
- `extension*` 保存另外三个共同起点的 900 ms 重放。同一方法的主盆证据仍使用 200 ms。
- `basin_wall.png`、`basin_cpu.png`、`audit_tradeoff.png`、`material_examples.png` 可由已完成的 `metrics.csv` 和 `starts.npz` 生成。

平板首次主扫描完成全部计算、独立复算和原始数组写盘后，JSON 汇总遇到 NumPy 整数序列化异常。逐臂原始计时和轨迹已保存。用修复后的 `--summarize-only --case slab` 重建汇总，所以平板共同循环的额外总开销保留空值，逐臂墙钟与 CPU 合计来自原始记录。圆柱主运行写入了共同循环的额外总开销文件。
