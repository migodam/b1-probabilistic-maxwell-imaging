# 峰值 16 的 GMRES 重启对照

6λ／96² 首档的峰值 \(\chi=16\) 压力组中，原九点支撑法有三件耗尽 192 次 Arnoldi 步。保持同一无损 VIE、同一个九点数值因子、相同材料和右端，把重启长度从 48 增到 128。物理假设是失败部分来自重启丢弃有效 Krylov 方向。Astra 对三件的原最坏列已在 Mac 上验证，单次长窗口使前向及伴随各列在不超过 120 步内通过完整原方程。

独立补充组固定四个已有压力几何和全部五个预定视图，共 20 个材料–网格视图。两臂从零起解同样的全部前向和相同种子的伴随列，最多 192 步、每四步检查、每对至多 100 秒及原全域逐列 \(10^{-8}\) 资格。偶数几何先短窗，奇数几何先长窗。选项在查看其余网格的同组结果之前冻结。主 r07 继续用原重启长度完成六法比较；本组用于检验可复现的失败修复。

复双精度基底和 Hessenberg 的显式主项为 \(16b(r+1)(s+r)\) 字节，其中 \(b\) 是同批源数、\(s\) 是支撑像素数、\(r\) 是重启长度。以较长窗计算两臂共同的分块上限，并加上与既有代码相同的全域向量和 FFT 预算。报告实分块、整卡峰值和 FFT、逆 FFT、三角解次数。每个视图只建立一次 cuDSS 数值因子，两臂都用该因子。冷估计按同一次实测输入及因子建立加各自的实际求解时间，另保留直接计时及所有未通过原门的回执。

```bash
python -B development_restart_pressure.py --data /path/to/track_A/dataset --out results/restart_16_cuda.json --views 6:96 6:128 8:128 10:160 10:192 --indices 0 1 2 3 --all-sources --restarts 48 128 --device cuda --exclusive
python -B summarize_restart_pressure.py --input results/restart_16_cuda.json --out results/restart_16_cuda_summary
```

Mac 全源复核用相同材料与 48／128 重启，设备 `cpu`，视图仅 `6:96`。四件压力材料的正伴随都核验了 48 列，支持从 1/4 到 4/4 的首档机制结论。

[冻结前的 Mac 代表列诊断](results/development_restart_pressure/6_96_p16.json) · [Mac 全源回执](results/development_restart_pressure/6_96_p16_full_sources.json) · [第一个正式压力组](verification/solver_first_pressure_r07_summary.json)

原 8λ／128² 的峰值 12 组出现相同的 192 步停滞。另取三个失败几何的原最坏正伴随列集合，对四件同测六列。Mac 的长窗使三件都在 116 步内合格。RTX 在原峰值 16 的配对完成后，把这一档的原四几何用 64+64 全源验证。该追加项在看到峰值 12 首档结果后确定，单独报告。

```bash
python -B development_restart_pressure.py --data /path/to/track_A/dataset --out results/restart_8l_12_cuda.json --views 8:128 --peak 12 --indices 0 1 2 3 --all-sources --restarts 48 128 --device cuda --exclusive
python -B summarize_restart_pressure.py --input results/restart_8l_12_cuda.json --out results/restart_8l_12_cuda_summary
```

## 8λ 峰值 16 的完整 Krylov 窗口

对固定右预条件算子 \(B=A_sP_s\) 与同一初始残差 \(r_0\)，经过总计 \(m\) 步的重启残差仍可写成 \(p(B)r_0\)，其中 \(\deg p\le m\) 且 \(p(0)=1\)。精确算术下，完整窗口的 GMRES 在这一多项式集合里取最小残差。于是，在同为 192 步的上限下测 128 与 192 的窗口，可以分辨剩余失败与一次重启的关系。实测资格仍由完整网格逐列审计。

Mac 先取三件原失败几何的最坏正、伴列并集（5、13、22、34、40、47）。在这些列上，128 窗为 0/3，192 窗为 2/3，两个修复几何分别在 148 和 168 步达标。剩余对象两向均用满 192 步，最坏正向残差约 8.05×10⁻⁷。RTX 随后用原四件的全 64+64 列比较同一组窗口。 [Mac 抽列回执](results/development_restart_pressure/8_128_p16_unrestarted_worst_columns.json)

RTX 等 192 步上限的全源配对中，通过数从 1/4 增至 3/4。余下的 0001 再把两臂总上限都设为 256，比较 192 窗和完整 256 窗。后者用 43.31 秒，在 204／200 步通过全部 64 正向及 64 伴随，最大原残差 9.16×10⁻⁹。前者用 48.08 秒，在上限处最坏正向残差为 4.93×10⁻⁷。RTX 的 256 步试验由 Mac 对同一六列的实际结果触发，仅涉及这一件。 [192 步四件](results/development_restart_pressure/r08p16/window_192_summary/PRESSURE_RESTART_ZH.md) · [256 步单件](results/development_restart_pressure/r08p16/window_256_summary/PRESSURE_RESTART_ZH.md) · [Mac 单件抽列](results/development_restart_pressure/8_128_p16_hardest_256_m4.json)

```bash
python -B development_restart_pressure.py --data /path/to/track_A/dataset --out results/restart_8l_16_full_192_cuda.json --views 8:128 --peak 16 --indices 0 1 2 3 --all-sources --restarts 128 192 --maxiter 192 --device cuda --exclusive
python -B development_restart_pressure.py --data /path/to/track_A/dataset --out results/restart_8l_16_object1_256_cuda.json --views 8:128 --peak 16 --indices 1 --all-sources --restarts 192 256 --maxiter 256 --device cuda --exclusive
```
