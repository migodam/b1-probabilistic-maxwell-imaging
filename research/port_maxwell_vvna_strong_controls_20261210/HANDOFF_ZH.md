# 数据与复算

新实验只重放父轮的 `closed_modal` 和 `near`。两套均是 `pmpc09_3d_01` 到 `pmpc09_3d_06` 六个已曝光母体的配对合成全波数据。完整观测 ID 形如 `pmpc09_3d_01/closed_modal/p4_k20_s70_r2_l1`。`legal.npz` 均为原文件，`sealed.npz` 用于端点写完后的材料及 H1/H2 评分。 [父轮原始合同](../port_maxwell_highq_parasitic_20261209/protocol.html) · [本轮复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-vvna-strong-controls-20261210)

|路径|用途|
|---|---|
|`PROTOCOL_ZH.md`、`METHODS_ZH.md`|冻结设计、旧法区别、无源与 Fisher 推导|
|`campaign.py`、`estimators.py`|合法复波重放、墙钟和停止原因|
|`score.py`、`verify.py`|复用父轮评分，复算原波、白化、材料、留出波及导数|
|`mechanism.py`|原波似然剖面、无源边界、同盒 Maxwell 距离|
|`evidence/scores.csv`、`summary.csv`、`paired_wins.csv`|逐件分数、全部格点中位值／IQR、逐件优势与配对数|
|`evidence/stage1_objects.csv`、`stage1_summary.csv`|全 S 误差、两阶段误差比、Fisher 有效秩和条件数|
|`evidence/lambda_sensitivity.csv`、`timing_repeat.csv`|权重网格、事后最优、归档与未摊销计时|
|`.artifacts/…/stage1/`、`fits/`、`timing/`|冻结的网络估计、材料端点、复波和计算收据|
|`.artifacts/…/predictions.npz`|材料与真实 H1/H2 复波预测。键为 `geometry__condition__index__method__variant`，波键另加 `__h1` 或 `__h2`，真材料用 `geometry__truth__index`|

复现包含两套原封存包、实际配对使用的归档基线、父算子依赖和本轮产物。解压至独占目录，在目录根安装 [依赖](requirements.txt)。如需检查原端点，直接对已生成的复现包执行 `score.py` 和 `verify.py`，把证据输出指向新的目录。生产由每进程一条 BLAS 线程的 Apple M4 完成，墙钟以复算所在机器为准。

```sh
vvna_study=research/port_maxwell_vvna_strong_controls_20261210
vvna_replay=.artifacts/port_maxwell_vvna_strong_controls_20261210/replay
python -B "$vvna_study/campaign.py" primary --out "$vvna_replay" --workers 6
python -B "$vvna_study/campaign.py" anchor --out "$vvna_replay" --workers 6
python -B "$vvna_study/campaign.py" lambda --out "$vvna_replay" --workers 6
python -B "$vvna_study/campaign.py" extended --out "$vvna_replay" --workers 6
python -B "$vvna_study/campaign.py" long_material --out "$vvna_replay" --workers 6
python -B "$vvna_study/campaign.py" timing --out "$vvna_replay" --workers 1
python -B "$vvna_study/campaign.py" seal --out "$vvna_replay"
python -B "$vvna_study/score.py" --out "$vvna_replay" --evidence "$vvna_replay/evidence"
python -B "$vvna_study/verify.py" --out "$vvna_replay" --evidence "$vvna_replay/evidence"
python -B "$vvna_study/mechanism.py" --out "$vvna_replay" --evidence "$vvna_replay/evidence"
python -B "$vvna_study/figures.py" --scores "$vvna_replay/evidence/scores.csv" \
  --predictions "$vvna_replay/predictions.npz" --output "$vvna_replay/figures"
```

各阶段从完整检查点继续。计时阶段需等其他反演进程退出。父轮几何、开关、采集和评分入口保留原位。 [研究裁决](REPORT_ZH.md) · [独立审计](AUDIT_ZH.md)
