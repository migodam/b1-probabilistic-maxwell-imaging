# 级联误差研究的复算与交接

[研究报告](REPORT_ZH.md) · [统计推导](THEORY_ZH.md) · [三维逐层比较](viewer.html) · [配对数据和求解代码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p4-noise-norm-20261212)

## 从保存的测量与数组复算

获取本轮 Release 中的 `pm-p4-replay-20261212.zip`，在一个独立目录中解开，保留点号开头的 `.artifacts`。下列命令从解开的根目录执行。只克隆网页仓库可看报告、CSV 和图，大型测量及预测在 Release 中。复算与从头拟合都不需要公开站点处于在线状态。

```bash
P=research/pm_ext_p4_noise_norm_bae_20261212
python3.13 -m venv .venv
export PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -m pip install -r "$P/requirements.txt"
bash "$P/reproduce.sh" replay
```

`replay` 也需要 scikit-rf，闭腔切线代码会载入原仪器模块。该命令复算材料误差、原始波、配对表、网格残差吸收、闭腔切线诊断、稳健效率、频率和迭代代价、图和切片页。它不会重启大规模反演。B 附带独立 NumPy [评分器](b/b_replay.py)，同时检查两个时限。另有[跨组检查](verify_p4.py)，从实际体积、复波和网络矩阵重组指标，用被动端出射波形式的另一套线性方程验证新码预测。各组最大差在[复算结果](results/crosschecks.json)。如需单独检查分支可用 `"$PYTHON" "$P/verify_p4.py" --only codes`，合法选项还有 A、B、freq 和 stability。

## 从固定母测量重新拟合

```bash
P=research/pm_ext_p4_noise_norm_bae_20261212
export PYTHON="$PWD/.venv/bin/python"
DEVICE=cpu bash "$P/reproduce.sh" full "$PWD/run-p4"
```

[复现脚本](reproduce.sh)调用 [bundle.py](bundle.py) 把母测量、历史起点和必要实现放进新实验根，拒绝覆盖非空目录。CPU 命令适合内存充足的计算节点。全程使用每个任务一个 BLAS 线程。重新运行时限试验会产生自己的超时记录。若中断，从新实验根运行 `bash research/pm_ext_p4_noise_norm_bae_20261212/reproduce.sh resume`，保留同一解释器和设备设置。若主扫频已封存、补充曲率诊断尚未封存，程序会利用原五锚前端缓存继续该诊断。要重新生成网页，执行 `"$PYTHON" "$P/render_site.py"`。报告中的解释、原始数值与结论属于已归档运行，换机拟合后新数表不会自动改写正文。

- A 重建的是本轮独立先验、误差估计和匹配续算。原 V8 同视图的完整 L2 材料解与原带噪测量作为固定输入。若要重做此前的材料初始化与采集，见[母高分辨率实验](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highres-3d-20261211)。`prior-check` 用已生成先验和误差矩测试白化及 RLC 雅可比。
- 本轮 A 在 Apple M4 上用 MPS 生成全部先验及运行 16³ 续算，12³ 整组改在项目远端 i9 CPU 上运行，离线反事实也交给远端。远端使用 Windows、Python 3.10.9、NumPy 2.2.6 和 SciPy 1.15.3，三进程按对象与阵列分配。各组内部的所有损失在同机同精度配对。MPS 使用复单精度迭代和 CPU 复双精度原方程复核。两条主求解路径的格林模板和场迭代均为复单精度，端口反应和材料切线转复双精度。独立 T4 复核自格林模板起使用复双精度。主比较不跨设备比速度。可在已安装 PyTorch 2.14.0 且 MPS 可用的 Mac 以 `DEVICE=mps DEVICE12=cpu DIAGNOSTIC_DEVICE=cpu` 重建对应的设备分配。计时、活动边界、非线性停机可能有差异。
- B 及 C 均在 Mac 单线程 CPU 完成。频率分支实际采用 Python 3.13、NumPy 2.5.5、Matplotlib 3.11.2、SciPy 1.18.1 和 scikit-rf 2.3.0。`requirements.txt` 按其他分支的 NumPy 与 Matplotlib 小版本统一，允许 `PYTHON_FREQ` 指向上述单独环境。B 配对时限包括五锚校准和材料求解，设备装配、留出另列。C 频率先做原对照，再做后补稳定性检查。
- 单独的分支入口见 [B 的设备与公式](b/B_METHOD_ZH.md)、[码域操作说明](c_codes/REPRODUCE_ZH.md)、[频域操作说明](c_freq/REPRODUCE_ZH.md)。母数据源与使用范围见 [B 的 23 项清单](b/b_inputs.csv)、[A 的观测全表](results/a_observations.csv)、[C 码域的条件表](c_codes/observations.csv)与[六条原扫频](c_freq/results/sources.csv)。除故障、位移和额外热噪方向外保留原始带噪读数。所有观测均为数值合成。

## 远端分派与隔离

`a_worker.py` 不依赖本地登录方式。可将拟合包交给 CPU 节点或 Colab 运行时。只包含所选网格的训练测量、名义几何、先导材料、误差矩和物理源码。下面的例子按本轮分派 12³。已封存的归档若要重算，请在单独目录保留原副本。

```bash
P=research/pm_ext_p4_noise_norm_bae_20261212
"$PYTHON" "$P/a_worker.py" --pack online12.tar.gz --grids 12
# 在一个空的远端目录，使用已装 NumPy、SciPy 的 Python
tar -xzf online12.tar.gz
python -B -u research/pm_ext_p4_noise_norm_bae_20261212/a_worker.py --workers 3 --grids 12
```

远端返回 `.artifacts/pm_ext_p4_noise_norm_bae_20261212/a/n12_*`。16³ 用同一程序的 `--grids 16` 可独立运行。只在两套输出收齐后，在主实验根用 `PYTHONPATH="$P" "$PYTHON" -c 'from a_fit import seal; seal()'` 检查 72 份端点并封存，随后运行 `a_score.py`。`--oracle --pack offline.tar.gz --grids 16 12` 要求本轮已封存。这一包才含体积投影与干净细网波，须另开离线目录，用 `--oracle --workers 3 --grids 16 12` 计算。收回 `counter/` 后用 `a_diagnostics.py --score` 汇总。独立算例的冻结、失效和复原规则详见 [A 的实验设计](A_FREEZE_ZH.md) 与[事后诊断计划](A_AUDIT_ZH.md)。

本轮最初 Colab 登录缺少运行时权限，12³ 主反演移至项目远端 CPU。用户级权限恢复后，使用独立的 T4 内核重解两套网格终点。本包不含登录信息、远端控制脚本或会话缓存。

## T4 复双精度核验

主拟合和核验分开。使用 [a_cuda.py](a_cuda.py) 的 `--pack` 生成只含 36 个终点材料、场方程源码和几何常量的包，每套网格一包。这个阶段不发送带噪测试波、真实材料或开关误差。原始日志在本轮工作目录，数值再现依靠 `cuda/audit16.npz`、`cuda/audit12.npz` 及[评分脚本](a_cuda_score.py)。下例中的远端目录由使用者指定，分配有 CUDA 的运行时后可在独立内核中运行。两档分别执行。

```bash
P=research/pm_ext_p4_noise_norm_bae_20261212
"$PYTHON" "$P/a_cuda.py" --grid 16 --pack input_p4_16.tar.gz
"$PYTHON" "$P/a_cuda.py" --grid 12 --pack input_p4_12.tar.gz
# 将两个小包置于独立的 CUDA 运行目录，进入该目录
for N in 16 12
do
    tar -xzf "input_p4_$N.tar.gz"
    python -B -u "research/pm_ext_p4_noise_norm_bae_20261212/a_cuda.py" --grid "$N"
done
```

把生成的 `audit16.npz` 和 `audit12.npz` 收回当前新实验根的 `.artifacts/pm_ext_p4_noise_norm_bae_20261212/cuda/` 后，在该实验根运行 `"$PYTHON" "$P/a_cuda_score.py"`。原共享实例在 16³ 的第 27 个端点后中断，当时 27 项已打印的求解耗时共约 124.69 秒，清单与波数组未完整收回，不计入核验。随后在本轮专用实例从头重算，保留中断日志。T4 环境为 Python 3.13.18，PyTorch 2.14.1+cu130，NumPy 2.4.6 和 SciPy 1.16.3。复算包使用 CPU 即可读既有核验结果。生成新核验需要独立的 CUDA 步骤，避免在无 GPU 的系统误启动该计算。新拟合请用新目录，防止拾取同名旧检查点。以上核验共享电磁模型，不消除粗网与细网的系统差。

## 证据保留与后续

- `.artifacts/pm_ext_p4_noise_norm_bae_20261212/` 下的 `prior/` 包含 8 份粗细网先验，`moments/` 含收缩、留一轨迹和协方差因子。`a/` 含 24 套先导、预报、72 份重建与求解历史。`counter/` 包含事后局部传播，`cuda/` 仅用于数值核验。
- `b/` 保留全部首轮和时限重跑，`c_codes/` 保留匿名包、注入真值和预测，`c_freq/` 保留频率输入、独立标签、主预测与稳定性诊断。母实验保持原目录名。可丢弃的内容为本轮作图缓存、中间分片、可重建的五锚前端缓存和重复传输件。
- 继续研究时，先以独立材料检验误差方向，再冻结损失与停止。准确开关下过度收缩、无故障白噪方差损失和 32 步曲率失败均为必保留的反例。本文不会依据已开封的六件去调整收缩比例、频率罚尺度或故障阈值。
