# Track D 复现

从 Inv_SLAM 根目录运行。建议先看每条的冻结合同、模型输入白名单和逐对象登记。持有原 Fresnel 文件与现有父研究公开观测的人可以重建全部比较。各主脚本都把在线输入和离线评分拆成独立入口。完整的本轮代码、表和图保存在项目外置盘本目录及既有 B1 项目的公开复现包。 [原研究手册](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/experiment_handbook/) · [TAP Campaign 父输入](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_tap_campaign_20261130/inputs.html)

## D1 连续剂量

同一个 `supplement_online` 便携输入的 332 个 ID、260 份实际观测。归档的旧路由和本轮两臂评分均从确切 ID 映射。D1 复现文档给出装载器、CUDA 路径、旧方法名、原物理检查点和源/接收离线评分。 [D1 冻结](sub1_unified_operator/FREEZE_D1_ZH.md) · [D1 运行命令](sub1_unified_operator/REPRODUCE_D1_ZH.md) · [D1 名册](sub1_unified_operator/OBSERVATION_LEDGER.csv)

公开包内的父研究目录中，`supplement_online_synthetic` 是位级相同的合成盲输入视图。可将它传给 `run_d1.py --bundle` 直接重放合成子矩阵。完整混合输入的实测部分按父研究及原 Fresnel 说明获取，生成后由同一入口重放。

## D2 二维

二维与 Track 4 使用相同的标量 TM 圆盘 VIE 正演和 11 月 29 日的 Soft-Visible、R8 NIE 源模块。`acquire.py` 先重放 SRAP 96² 和 Austria 150² 的父材料，再生细网观测。复现包里的 `synthetic_public_compact.npz` 可以按底下的 `compact.py restore` 命令直接复用本轮归档公共观测。细网材料的公开来源和取法见冻结文档；各臂 32²，真值只供离线评分。 [二维冻结](sub2_interleaved_hardware/synthetic/FREEZE_ZH.md) · [SRAP 父研究](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/srap-cie-array-study-20261121) · [TAP 父研究](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_tap_campaign_20261130/)

```sh
study=.artifacts/hc_cie_large_scale_20261130/track_D
synth="$study/sub2_interleaved_hardware/synthetic"
python=Gaussian/.venv_nn/bin/python
"$python" -B "$synth/acquire.py" --output "$synth/replay" --workers 3
# 或从已归档的盲训练数据重放
# "$python" -B "$synth/compact.py" restore synthetic_public_compact.npz "$synth/replay"
# cp -a "$synth/run/offline" "$synth/replay/"
"$python" -B "$synth/invert.py" --output "$synth/replay" --workers 3 --label local
"$python" -B "$synth/evaluate.py" --output "$synth/replay" --workers 3
"$python" -B "$synth/figures_d2.py" --output "$synth/replay" --figures "$synth/replay_figures"
```

跨机分片用 `--objects` 指定完整物体。原账 Mac 跑 Austria 和 s2d_001–004，XINAN 跑 s2d_005–012。Windows 从 `transport.py send` 生成便携数据和已用源码，`windows_cpu.cmd` 启动后返回检查点。把返回结果和 `COMPLETION_windows.json` 合并到 `run` 才开放原评分。生成与材料评分全程使用一个原 Maxwell 方程。`report_d2.py` 的正式时钟表读取前述 Mac 和 Windows 的已保留收据；在单机重放下直接取 `METRICS.csv` 的时间列和本机 `COMPLETION_local.json`。 [二维几何判据](sub2_interleaved_hardware/THEORY_ZH.md)

## D2 暗室与三维

Fresnel 的两年原数据先依 IOP 及 Fresnel 归档下载说明取得。`prepare_d2.py` 从原频点与实际逐源掩码生成等独立边训练视图及相同的源、接收、双未见交集。四方法逐频盲反演，预测封存后计算复场差。原 `.exp` 作者与许可条款沿官方发布。 [D2 Fresnel 完整命令](sub2_interleaved_hardware/fresnel/REPRODUCE_ZH.md) · [Fresnel 原始实验网站](https://www.fresnel.fr/3Ddatabase/) · [2005 实验标定论文](https://doi.org/10.1088/0266-5611/21/6/S09)

三维 `simulate.py` 使用已有双极化全文矢量 DDA，细网 24³、逆解 12³，CPU 和 CUDA 的实际操作分别计时。`invert.py` 只读带噪数据和公开几何，封存后再运行 `score.py` 和 `figures.py`。 [D2 三维完整命令](sub2_interleaved_hardware/vector/README.md)
