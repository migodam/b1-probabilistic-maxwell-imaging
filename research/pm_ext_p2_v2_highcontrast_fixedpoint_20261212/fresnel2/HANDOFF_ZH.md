# Fresnel 第二次开发的交接与复算

[主报告](REPORT_ZH.md) · [正式合同](FREEZE_ZH.md) · [端点登记](SPECTRUM_ZH.md) · [固定材料前向](FORWARD_ZH.md) · [独立算术检查](public_checks2.py)

## 恢复边界

以项目根目录为工作目录。本次只新增 `research/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/fresnel2/` 和私有的同名 `.artifacts/` 结果。首轮目录 `../fresnel/` 和母版档案均作只读输入。Geffrin 与 Sabouroux 的 IOP processed 处理版用于训练，数据族为 fresnel3d_iop2009_pp13_tp5_20261208。独立对象只有 TwoCubes 和 CubeSpheres 两件。旧几何与旧分数已经曝光。不能将后续重跑称作新的实物盲测。

- 合法训练包、标定及空键在 `.artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed/`。只有这五个数据文件及核验过的求解代码进入私有计算环境。
- 离线评分读取 `.artifacts/port_maxwell_gpu_fresnel_20261207/scorer_raw/`。原始测量、所有留出实际值、账号信息、所有波数组和私有压缩包均不可随公开材料发布。选择算法的代码在 [selection.py](selection.py)，不导入本地评分器。
- 此次私有结果根为 `.artifacts/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/fresnel2/`。训练探针存放于 probe，PP 留角开发存放于 pilot，正式终点在 official 下按 target-01 或 target-03 再按臂名区分。Native 和新增九臂分开计时。NoCap、NoTV、NoGroup、Plain 的训练器都是 Port-Cayley，应以目录与 manifest.variant 识别干预。24³ 的所有候选在每臂 sealed.npz 的 proposals 内，receipt.json 以 id 逐点关联，原方程每列残差在 residuals.json。最终原物理和仪器预测在 prediction.npz。official/trace、official/48、official/pilot_replay、official/verification 依次为三频中途读出、48³ 三频诊断、PP 内验复核、7.25 GHz 端点全谱与独立核查。终点材料、训练收据与盲测预测的关联哈希保存在 verification 的 links.json 和 [radii.csv](evidence/radii.csv)。official/forward 中的逐步预测原波、精确参考和终点电流只留在私有归档，前向误差见 [forward.csv](evidence/forward.csv)。
- 受理、早停和时间边界不因离线读出改变。阶段顺序为探针、原生、开发、正式、端点、固定材料前向，阶段清单完整记录在 [provenance.json](evidence/provenance.json)，结果收据见 [seals.json](evidence/seals.json)。原机环境为 Tesla T4 15,360 MiB，驱动 580.82.07，Python 3.13.18、CuPy 14.0.1、NumPy 2.4.6、SciPy 1.16.3。还需要 CUDA、cuFFT、threadpoolctl。私有结果不能直接用别的运行替换。

## 仅复核公开派生结果

只需本目录、NumPy 和 Matplotlib。第一条测试直接从实际源码提取纯函数。第二条独立复算两个实物共 20 个终点的材料、三个切面、体积、五组波误差合并、方向胜负、合法选择、时限和全谱半径，并核对开发倍率。它不能验证单条 IOP 原波。后二条重建中文附表和图。一级和二级表内浮点值用小数比例，图表按需转换为百分数。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
src=research/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/fresnel2
python "$src/verify_math.py"
python "$src/public_checks2.py"
python "$src/tables2.py"
python "$src/figures2.py"
```

## 在有原始观测授权的离线机复算

上级项目需要保留以下只读依赖。

- `research/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/fresnel/` 的 physical.py、inverse.py、campaign.py、endpoints.py、packet.py、evaluate.py，以及 evidence 中的 provenance.json、summary.csv、historical.csv、materials.npz。旧表和旧材料只用于离线历史比对，端点诊断复用原方法定义。
- `research/port_maxwell_gpu_fresnel_20261207/` 的 bench_dyadic.py。它的 refine 目录需要 fresnel_dbim.py、cie3d.py、kernel3.py、batched_vie.py、gpu_backend.py、block_recycle.py、fourier_local.py，以及仅用于本地评分的 fresnel_geometry_score.py。

保留前述单线程设置和 src 变量。以下前两条仅校验训练和 PP 开发。第三条在所有预测封存后校验每列原 VIE 残差、重新计算先验、核验受理点与掩码、逐频重建仪器校正关系、逐键核查过程读出与终点预测、检查 48³ 读出、谱和每步自洽 PP 轨迹。第四条在第三条完全通过后才读取实测留出和标称几何。最后一步由候选数组重算实际方向差，使用同一实物的方向配对，既不换点也不选臂。

```sh
python "$src/verify2.py" status
python "$src/verify2.py" pilot
python "$src/verify2.py" check
python "$src/score2.py"
python "$src/mechanism2.py"
python "$src/public_checks2.py"
python "$src/tables2.py"
python "$src/figures2.py"
```

## 在私有 GPU 上从零重放

创建独立的项目副本，使用空的本轮私有结果目录。先在有授权的离线机上核验并打包合法输入。程序逐阶段检查文件名和 SHA-256，禁止将留出字段塞入空预测键。只打包冻结时的求解代码，保留全部阶段清单。

```sh
python "$src/replay2.py" pack
```

生成的 private_replay.zip 含官方 PP 处理视图，仅供授权者本次私有重放。在用户级专属 GPU 的独立空目录解压，运行下一条。它先验证所有 SHA-256，再串行启动 probe.py、native.py、protocol.py、official.py、diagnostic2.py、forward2.py。已封存阶段按收据恢复。任务中断时须保留失败日志，不能借恢复重选本次候选。热态、驱动和计时波动可能改变停止步，应以重放本身的时间收据计分。

```sh
python replay2.py run
```

取回原始结果目录 probe、pilot、official 与 probeRun.log、nativeRun.log、pilotRun.log、officialRun.log、diagRun.log、waveRun.log，放到该独立副本的本轮私有结果根。使用获授权的 Colab CLI 可以按以下方式只拉取自己的十二份归档和日志。下载器验证 ZIP、文件类型、路径与已存在数组的校验值，并在成功解包后移除本次传输的临时压缩文件。严禁将本地评分数据上传到计算端。

```sh
python "$src/receive.py" probe_done native_done pilot_done results_target-01 results_target-03 \
  trace_target-01 trace_target-03 ledger fine_target-01 fine_target-03 diagnostics forward_done \
  --config "$PRIVATE_CONFIG" --session "$SESSION" --folder "$REMOTE_FOLDER" --logs
```

取回后按上节执行本地核验和评分。非公开数组需保留原始记录。公开复核依赖 evidence 中的 CSV、JSON、tables_zh.md、materials.npz 和 eigenvalues.npz。前一个 NPZ 只有本次与两份旧的实材料、原生受理轨迹、公开标称参考及其切面，后一个只有两件端点的 12 组复特征值。公开图均可从这些数据重新生成。
