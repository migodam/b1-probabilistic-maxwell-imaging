# Fresnel P2-v2 复算与交接

[实验报告](REPORT_ZH.md) · [接收空间消元](THEORY_ZH.md) · [首批冻结](FREEZE_ZH.md) · [梯度先验与读出追加冻结](FREEZE_H1_ZH.md) · [补充诊断](FREEZE_DIAGNOSTIC_ZH.md)

## 资料界限

本目录公开的是算法、匿名收据摘要、派生材料和汇总误差。目标为 Institut Fresnel 的 TwoCubes 与 CubeSpheres 两件实物，原作者、观测版与曝光见 [开发登记](DESIGN_ZH.md)。数据来源和取得方式见 [实验手册](../../experiment_handbook/README.md) 及 [Institut Fresnel 目录](https://www.fresnel.fr/3Ddatabase/parameters.php)。请按实际数据使用权限恢复同版归档。第一次研究与本次复算有共同曝光史，不适合称为研究者首次盲测。

项目根目录下保留以下对应关系。

- 原仪器校准和匿名合法视图位于 `.artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed/`。两个 `*_fit.npz` 只含 `keys,waveform`，两个 `*_predict_keys.npz` 只含 `keys`。第五个文件为校准 `calibration.json`。
- 历史评分原档只读，位于 `.artifacts/port_maxwell_gpu_fresnel_20261207/scorer_raw/`。旧 T4 封存位于 `.artifacts/port_maxwell_gpu_fresnel_20261207/colab_t4/fresnel_verified_sealed/iop_processed/`。这两个位置都只在离线机使用。
- 共同源文件在 `research/port_maxwell_gpu_fresnel_20261207/refine/` 和它的上一级。首批与追加运行包分别记录文件哈希，见 [来源](evidence/provenance.json)。
- 本轮原始轨迹、非受理建议、波形和每列残差位于 `.artifacts/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/fresnel/`。首批在 `official/<target>/<arm>/`，追加批在 `official/h1/<target>/<arm>/`，细格在 `official/48/<first|h1>/<target>/<arm>/`，端点谱复核在 `official/verification/`。共同受理步的独立读出在 `official/checkpoints/`。开发 B–E 依次位于 `pilotB` 到 `pilotE`，开发 F 在 `official/pilotF`。

## 只读复核现有结果

建议设置单线程以减少无关的计时波动。只需验证公开派生数据时运行末两行，无需实测原档。[公开算术复核](public_checks.py) 从体积、单频误差和特征值独立重算聚合指标，检查配对关系和时间，不能替代实测原波核查。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
src=research/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/fresnel
python "$src/check_schur.py"
python "$src/replay.py" check-pilots
python "$src/evaluate.py" status
python "$src/evaluate.py" check
python "$src/evaluate.py" score
python "$src/make_tables.py"
python "$src/public_checks.py"
python "$src/figures.py"
```

`status` 仅校验训练和仪器重放，`check` 逐个检查两轮拟合、早停候选预测、最终预测和细网格读出的封存与每列残差，`score` 在完整检查后才加载留出计分表与几何。物理键按频率、发射方位、发射极角、接收方位、极化对应。受饱和影响的 PP 均按母评分器的合法行处理。旧三条基线的物理波和体积分数评分也从原数组重算并和母表互校。

## 从零复跑

在单独的复现实验副本中先恢复合法输入和母项目代码。原始运行使用 Colab Tesla T4，Python 3.13.18、CuPy 14.0.1、NumPy 2.4.6、SciPy 1.16.3。GPU 程序包含 CUDA RawKernel，需匹配的 CUDA 和 cuFFT。下列步骤只为获得授权的同一项目私有计算资源提供打包方式。

```sh
src=research/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/fresnel
python "$src/replay.py" pack
```

生成的 `private_replay.zip` 含合法 PP 波，留在私有工作区。按 [packet.py](packet.py) 的白名单打包，不含原始实测、留出测量、标称材料或评分程序。将该包放入专属空目录，在 GPU 主机解包后串行执行下面的命令。

```sh
python replay.py run
```

[replay.py](replay.py) 先按 [开发版本差异](evidence/development_versions.json) 恢复早期源码并逐一校验哈希，再运行 B–E。正式首批入口为 [campaign.py](campaign.py) 的 `all`，追加批和细化读出入口为 [second.py](second.py) 的 `all`，端点独立核验为 [endpoints.py](endpoints.py)。[raw_control.py](raw_control.py) 对暖 FFT 的原样材料复核训练 PP。[recycle_control.py](recycle_control.py) 在同一 T4 重放原版线性求解器与新独立列批量求解器。[trajectory.py](trajectory.py) 为两个正式批次的所有软波与 LM 受理步做独立三频读出。正式训练每次均创建新进程，已封存的条目恢复前会检查哈希。墙钟和热态变化可能影响截止点，须按本次收据重算，不能直接用旧胜负替代。正式批单独恢复时可在同一私有目录再次运行对应入口。

将 GPU 上的 `pilotB`、`pilotC`、`pilotD`、`pilotE` 和 `official` 结果目录完整取回本次私有归档后，在离线机执行前述检查和评分。使用已获授权的 Colab CLI 时，也可分段使用 [receive.py](receive.py) 获取已封存的同名 ZIP。下例省略账号和凭证，`--session`、`--config`、`--folder` 只指向自己本次的作业。

```sh
python "$src/receive.py" pilotB pilotC pilotD pilotE \
  target-01_finished target-03_finished logs pilotF \
  h1_target-01_finished h1_target-03_finished extra_logs \
  fine_target-01 fine_target-03 endpoints raw_check recycle checkpoints \
  --session "$SESSION" --config "$PRIVATE_CONFIG" --folder "$REMOTE_FOLDER"
```

已存在且内容不同的数组拒绝覆盖。独立副本便于保留首批原始失败记录。完整步骤不会将任何留出或原始测量上传到计算端。

