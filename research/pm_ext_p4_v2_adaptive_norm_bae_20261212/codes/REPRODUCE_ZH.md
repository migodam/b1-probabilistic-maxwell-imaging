# 复现四频错档检测与网络预测

[研究结论](REPORT_ZH.md) · [决策冻结](FREEZE_ZH.md) · [封存后机制诊断](DIAGNOSTIC_ZH.md) · [匿名映射](observations.csv)

## 从保存的输入和前端预测评分

从项目根目录运行。当前环境使用 Python 3.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1。脚本限单进程、单 BLAS 线程，默认以 nice +8 运行。需要第一轮的 `research/pm_ext_p4_noise_norm_bae_20261212/c_codes/{common,invert}.py`、高分辨率实验的 `contract.py` 和 `stages.py` 及寄生负载实验的 `network.py` 和 `design.py`。

```sh
C=research/pm_ext_p4_v2_adaptive_norm_bae_20261212/codes
export PYTHON=Gaussian/.venv_nn/bin/python
export PM_CODES_V2=.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/codes
bash "$C/run.sh" score
```

`PM_CODES_V2` 应指向包含 `legal/`、`pilot/`、`pred/`、`offline/`、`sealed.json` 的目录。脚本先检查 36 份训练条件的预测封存，再输出逐件结果、ROC、条件似然复算及矢量图。后验诊断重新计算局部删码与条件重抽，未启动任何体积正演或三维材料反演。结果 CSV 和 SVG 写在此脚本目录，复现时对应的诊断用时会更新。

## 从旧码域数据重建

第一轮匿名输入和预测来自 [P4 复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p4-noise-norm-20261212)。若缺少，按[第一轮说明](../../pm_ext_p4_noise_norm_bae_20261212/c_codes/REPRODUCE_ZH.md)从高分辨率 CPU 母数据恢复。原始 P4 目录应包含 `legal/`、`offline/`、`predictions/`、`sealed.json`。

```sh
C=research/pm_ext_p4_v2_adaptive_norm_bae_20261212/codes
export PM_CODES_V1=.artifacts/pm_ext_p4_noise_norm_bae_20261212/c_codes
export PM_CODES_V2=.artifacts/pm_ext_p4_v2_adaptive_norm_bae_20261212/codes_replay
bash "$C/run.sh" full
```

- `prepare.py` 负责离线匿名化，经原四错档前缀生成缺少的第三个刻度。已存在的训练波及拟合网络只按当前样本、当前条件复制。
- `pilot.py` 只补齐缺少的先导网络。 `detect.py` 只使用设计、当前匿名训练波和先导。若中断，用相同运行目录执行 `bash "$C/run.sh" resume`。预测用原子改名保存。要从头重跑，请指定新的运行目录。
- 可独立执行 `bash "$C/run.sh" verify` 复拟 36 份输入的 L2 与 Student-t 先导并输出 `pilot_replay.csv`。该步骤不改预测或评分文件。若关心时间边界，程序 `score_detector.py` 的 `frontend_seconds` 使用原保存的先导耗时。文中另以本轮 `pilot_replay.csv` 每行的 Student 秒数按 i 加上 `per_object.csv` 的 `detector_seconds` 后取中位数给出同轮工作估计，两个时间来自分开的实际调用。
- `score_detector.py`、`diagnose.py` 和 `plot.py` 依次负责离线评估、模型诊断和矢量图。主判决与条件重抽互相隔离。

## 三维求解接口

前三十个匿名编号 000–029 对应六件原容差、零到四个错档，顺序打乱。030–035 是预留的前端精确开关纯热对照。匿名编号只用于访存。每个 `legal/iii.npz` 含 `y`（4 频×24 码×4 收×4 发）、每实维标准差 `sigma`。 `legal/design.npz` 含 `codes`、`gamma`、`background_s`、`frequency_ghz` 与未见码名义表。

- `pred/iii.npz` 的 `gamma` 为 4×24×12 的修正终止。 `weights` 是 4×24 的全 1 权重。三维反演用原 `y`，只替换训练时的终止表。正常 H1 和带外 H2 预测仍用母实验的未受故障影响的名义端接。
- `decision` 是 24 个布尔判决，`code` 为 24×12 的修正状态号。 `score` 是每码竞争模型的对数混合似然比。 `scores[c,h,a]` 保存把第 c 个码的第 h 个隐藏端换到 a 档的对数似然比，原档记零。 `initial_*` 对应第一次扫描。 `network` 与 `held` 的方法轴按 L2、逐复数 Student-t、自动修正排列，未见码只作前端预测。
- `offline/labels.json` 保存 i、target、k、mode 和母 ID。 `offline/iii.npz` 含正确状态、故障位置、功率波差、真实散射网络及未见码的生成与另加噪声的观测。上述字段只供封存后评分。
