# 从功率波到材料图和独立留出得分

[下载完整证据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/mimo-invfree-cie-20261201) · [研究报告](REPORT_ZH.md) · [冻结协议](FROZEN_PROTOCOL.md)

所有命令从解包后的研究目录执行。证据包保留正式 136 份观测、材料和留出数组、在线预测、原始记录、评分器与图。只复算评分时可直接从 `data/` 和 `predictions_*` 开始。重新造数和反演使用新的输出位置。

## 环境

原运行使用 Apple M4 的 ARM64 Python 3.13.13，并将每个反演进程的数值线程限制为一。复跑墙钟受设备和并发调度影响。已保存的候选和真实墙钟见各预测文件中的 `receipt`。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
```

## 独立细网造数

```bash
python generate.py --cohort development --output replay_development
python generate.py --cohort confirmation --output replay_data
```

材料生成器随包提供。原 Inv_SLAM 的历史 SRAP 标签若在预期路径存在，生成器会复核同 ID 的面积平均。独立解包可直接从原始种子重建，并使用本轮封存的 `data/truth` 对比。[正演合同](FORWARD_CONTRACT_ZH.md)

`public/` 是反演的一般输入。只有 Oracle 方法读取 `oracle/` 的阻抗。`truth/`、`heldout/`、`audit/` 供离线评分与物理复核。`public/observations.json` 列出完整观测 ID。

## 盲反演

```bash
python validate_inverse.py --audit replay_inverse_implementation_audit.json
python run_inverse.py --public-dir replay_data/public --oracle-dir replay_data/oracle \
  --output replay_predictions_core --workers 4 --seconds 4 --select '*' \
  --arms blind joint explicit oracle implicit implicit_gls raw_profile
python run_inverse.py --public-dir replay_data/public --oracle-dir replay_data/oracle \
  --output replay_predictions_native --workers 4 --seconds 4 --select '*' \
  --arms blind_native oracle_native
```

反演保存已完成物理审计的 4 秒与 2 秒预算候选、各方法目标、复功率波、端口平衡和停机原因。经典 CIE 对照所需的历史 R8 源码随包提供。[反演合同](INVERSE_CONTRACT_ZH.md)

四个预先指定的条件另有 12 秒配对运行，供判断 4 秒预算对结论的影响。

```bash
python run_inverse.py --public-dir replay_data/public --oracle-dir replay_data/oracle \
  --output replay_predictions_long --workers 4 --seconds 12 \
  --manifest inverse_long_budget_manifest.txt \
  --arms blind joint explicit oracle implicit implicit_gls raw_profile
```

## 离线复算与作图

用封存的原观测和候选复核正式结果，保留随包原评分文件。

```bash
python review/replay.py --label replay_saved
python review/gates.py --label replay_saved
python review/material_panels.py --label replay_saved --figure-dir review/replay_saved_figures
python review/error_panels.py --label replay_saved --figure-dir review/replay_saved_figures
```

对上面的重跑使用下列路径。评分程序用独立粗网线性解重算训练波、留出波和材料区指标。可用 `--data-dir` 与 `--prediction-dir` 指向其他成套输出，以不同 `--label` 保留原记录。

```bash
python review/replay.py --label regenerated --data-dir replay_data \
  --prediction-dir replay_predictions_core --prediction-dir replay_predictions_native
python review/gates.py --label regenerated
python review/material_panels.py --label regenerated --data-dir replay_data \
  --core-dir replay_predictions_core --native-dir replay_predictions_native \
  --figure-dir review/regenerated_figures
python review/error_panels.py --label regenerated --figure-dir review/regenerated_figures
python review/replay.py --label regenerated_long --data-dir replay_data \
  --prediction-dir replay_predictions_long --expected-budget 12
```

## 重建网页

```bash
python -m pip install Markdown==3.11.4 latex2mathml==3.81.1
python render_report.py
```
