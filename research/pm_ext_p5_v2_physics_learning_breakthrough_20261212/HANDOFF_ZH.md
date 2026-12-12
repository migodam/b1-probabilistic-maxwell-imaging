# P5-v2 复现入口

[第四轮完整复算](denoise/HANDOFF_ZH.md)给出四份数值包、125 个开域进程、同一 L4 上的 12 个母法长预算对照，以及闭腔和实物的独立复演。

第三轮的[全域 24³ 复算入口](native/HANDOFF_ZH.md)列出三份数值包、411 个封存端点、复波和交互图生成命令。只复演[守恒子格与前次确认](refinement/HANDOFF_ZH.md)时使用前两份数值包。下文保留首次冻结结果、原始训练与输入准备流程。

[主报告](REPORT_ZH.md) · [独立开发](LOOPS_ZH.md) · [冻结合同](FREEZE_ZH.md) · [原始观测 ID](evidence/inputs.csv) · [三维数据与复波](atlas.html) · [速度与盲波](frontier.html)

## 存档和输入边界

使用 [项目仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging) 对应版本的代码和 [数值归档](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-physics-learning-20261212)。压缩包按仓库根目录展开。已有工作区内请使用新的复现目录，保留原始收据。合成数据的合法输入与离线真值物理分目录。数值归档由 [允许清单](package.py) 构建，不包含云端登录文件、运行时连接配置、第三方实测原件。

- 开域名义设计、相同带噪测量、两套历史求解、离线材料和 H1/H2 在 .artifacts/port_maxwell_highres_3d_benchmark_20261211。上游数据按 [基准合同](../port_maxwell_highres_3d_benchmark_20261211/contract.py) 和 [评分器](../port_maxwell_highres_3d_benchmark_20261211/score.py) 解读。切勿把 vault 或历史预测提供给训练和推理进程。
- 本轮数值目录为 .artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212。data 下训练、开发、压力各自独立。models 是权重和优化记录，panel 是未评分的原始预测和耗时，val/dev1 至 dev5 为开发轨迹，ood/pressure 为高对比压力。temp 保存反投影矩阵与早期原型日志。不同版本之间没有模型自动继承。
- 旧诊断样本 032 只用于 [相同二次子问题的数值对照](solver_pair.py)。它与新造的 230 件及原六件测量分开。闭腔另有 [闭腔输入 ID](cavity/inputs.csv) 和 [原始模式对照合同](cavity/FREEZE_ZH.md)。
- [实测重放](fresnel/HANDOFF_ZH.md) 和 [闭腔重放](cavity/METHODS_ZH.md) 各有自己的封存及评分入口。实测按原作者 IOP 数据页获取，必须使用相同的已处理版本和 TwoSpheres 校准。只复查报告中已保存的比较图时无需重新获取原始数据。

## 快速复算已封存结果

命令在仓库根目录执行。建议在独立的项目副本操作。主线实测开发环境为 macOS arm64、Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、PyTorch 2.14.0、Matplotlib 3.11.1。绘图基于 Matplotlib，生成 HTML 另需 Markdown。以下代码使用本机 Python 的虚拟环境。已有环境可直接给 PY 指定解释器。

~~~bash
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
python3 -m venv .venv-p5v2
PY=.venv-p5v2/bin/python
"$PY" -m pip install -r "$U/requirements.txt"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
"$PY" "$U/data/validate.py"
"$PY" "$U/development.py"
"$PY" "$U/dev_score.py" ood pressure
"$PY" "$U/supplement.py" audit
"$PY" "$U/seal.py"
"$PY" "$U/offline.py"
"$PY" "$U/hardware.py"
"$PY" "$U/supplement.py" score
"$PY" "$U/tables.py"
"$PY" "$U/costs.py"
"$PY" "$U/diagnostics.py"
"$PY" "$U/panels.py"
"$PY" "$U/residuals.py"
"$PY" "$U/atlas.py"
"$PY" "$U/frontier.py"
"$PY" "$U/build_site.py"
~~~

这里执行的是已保存预测的审计与重评分。封存检查需要 60 条独立作业的 240 个预测端点。检查预测形状、每状态可行性、全部正演残差、每次接受的原波下降、同物同档硬件配对，才允许解封。此处的封存属于程序流程，不声称提供物理隔离或对恶意改写的防护。影像方不需要载入旧长程结果来产生预测。前端逐项差异表也只在全部配对结束后生成。

## 重新造波、训练与求解

以下命令另起一个空数值目录，仍使用相同上游名义设计与既有测量。设置 PM2_ROOT 后主线算子改用新数值目录。先保留发布版 evidence、HTML 和图件的独立副本，审计脚本会重新生成报告数表。data 与 models 不应与 panel 同处于可被训练代码任意枚举的公共样本池。脚本只按冻结目录和编号读指定键。

~~~bash
export PM2_ROOT="$PWD/.artifacts/p5v2-new-run"
mkdir -p "$PM2_ROOT/temp"
nice -n 19 "$PY" "$U/data/low_impact.py" --device hybrid_mps --out "$PM2_ROOT/data" --stop-file "$PM2_ROOT/temp/pause_data" --budget .34
"$PY" "$U/data/validate.py" --out "$PM2_ROOT/data" --receipts "$PM2_ROOT/receipts"
"$PY" "$U/ports.py"
nice -n 19 "$PY" "$U/fit_frozen.py"
"$PY" "$U/solver_pair.py"
nice -n 19 "$PY" "$U/queue_jobs.py" --indices 0,1,2,3,4,5 --arms C,INIT,A,CAL,RAW --fraction .40
"$PY" "$U/experiment.py" --split ood --tag pressure --indices 0,1,2,3,4 --backend mps --model final200 --arms A --policy "$U/evidence/policy.json"
"$PY" "$U/dev_score.py" ood pressure
"$PY" "$U/seal.py"
"$PY" "$U/offline.py"
"$PY" "$U/tables.py"
"$PY" "$U/residuals.py"
~~~

这是使用本机 MPS 统一重演的入口。新样本的造波时钟在 PM2_ROOT/receipts 下，每次训练记录在对应模型的 clock.json，逐臂在线费用由 tables.py 写入 evidence/ledger.csv。新重放不应将原存档设备补充、开发、造波与冷进程账单混入新一次的统计。存档采用分机运行，复现原始设备划分请遵循下文云端段落及 [分段造波](data/DESIGN_ZH.md)。新数值目录若要使用先行 MPS 附表，需保留同轮单独运行结果。

造波器按 [固定顺序](data/sample_order.py) 流式生成，压力时暂停。CPU 限额为相邻样本间按累计 CPU 秒限速，单个求解允许使用一个线程。排队等待与单个成像调用时间分列。程序间有暂停需要时，在 PM2_ROOT/temp 创建名为 pause_queue 的空文件，作业在下一次启动前退出。保留每个已完成的 JSON 与 NPZ，移开该文件后用相同命令续跑。本轮 [实测设备与时钟](evidence/jobs.csv) 按各条件记录。相同物体同档五臂须用同一后端。设备不同或其他负载抢占，计时不可逐位复现。

在已有数据目录只重放推理时保留模型 current.pt、clock.json、公共投影 temp/bps.npz 和上游合法测量。以新的 PM2_ROOT 指向包含这些项的空白重放目录。无需调用训练。训练按 [冻结规则](evidence/lock.json) 读取 200 件训练与 25 件验证，固定 1500 步，每 30 步及第 1 步按验证均值选择。若要复算前两轮，可在新目录分别执行以下命令。

~~~bash
"$PY" "$U/train.py" --name pilot20 --train 20 --val 5 --steps 240 --batch 5 --every 20 --device mps
"$PY" "$U/train.py" --name mid50 --train 50 --val 10 --steps 450 --batch 6 --every 30 --device mps
~~~

各轮从同一初始随机种子开始，训练步、批次和验证范围按各轮约定。即便随机种子相同，不同系统的 MPS 与 CUDA 数值次序也可能改变所选检查点。校准比较必须使用同一组已保存权重。

## 文件与时钟的读法

- [公开观测](evidence/inputs.csv) 给出每个数据集与版本。训练生成的 230 个唯一根种子、介质族、SNR、耗时、24³ 峰值和激励状态见 [材料清单](data/materials.csv) 与 [逐频原方程](data/states.csv)。独立流索引和生成器约定见 [设计合同](data/DESIGN_ZH.md)。
- [反演代码](inversion.py) 中初值、六步、粗网终点和细网终点分别写成 seed、six、coarse 与 fine。每个端点有 x、material、fit、h1、h2。x 是 12³ 的均值，material 是原生材料。H1 含四频、24 码、2 个探头和 4 个发射模式，H2 存完整四口矩阵，只取上三角独立读数。history 保存初始零场到第十个状态的粗格参数。
- [原波试探](evidence/trajectory.csv) 保留成功和拒绝。transport 表示换网重建当前点，不计作物理下降。未形成候选便退回的低预测下降方向也计入[二次模型](evidence/quadratics.csv)。达到上限或循环退出不等于满足 KKT。
- [端点时钟](evidence/forecasts.csv) 的 charged_s 含该臂测量读取、适用的单次权重装入、在线运算和该端点 H1/H2 读出，包含校准臂数值合成弯缆的时间。独立物体间不传递任何状态。主终点不承担另外三个可选停止点的读出，它们计入 [整作业账本](evidence/ledger.csv)。冷进程启动、解释器导入、排队、已有带噪测量的采集、共用投影装配、训练、离线评分分开。历史 PM 与 Fisher 采用已存的 charged_seconds。
- [训练账本](evidence/learning.csv) 中 prep_s 含装载、特征和优化器初始化，optimization_s 含训练、开发检查和选权重。learning_val 的 IoU 取体平均标签，正式 scores 的 iou_30 用粗格重复后和 24³ 真值比较。用户的四项红线按后者判断，原生 IoU 另报。
- [复波指标](evidence/scores.csv) 中 h1_sigma、h2_sigma 对带噪波，clean_sigma 对同控制条件的无噪波，raw_rel 是绝对端口读数的相对误差，contrast_relative 剔除空场。thermal 使用每个终点两组各 0.5% 上尾的联合检查。各定义见 [公式](THEORY_ZH.md)。

## 云端边界

Colab 由当前用户在自己的主机完成登录。脚本不需要共享或导出凭据。[训练分包](data/package.py)、[开域分包](cloud.py)、[实测分包](fresnel/packet.py) 独立维护。新运行环境必须先按相应分支准备合法输入。实测白名单限匿名拟合波、仪器参数和预测几何。云端测量回传只包含计算输出。运行时配额和 Drive 授权由各自服务控制。

### 原始配对的实际设备划分

[造波记录](data/summary.json) 中 200 件训练体有 157 件由 M4 MPS 生成、28 件由 Colab CPU 生成、15 件由 L4 生成。25 个验证体在 M4，5 个压力体在 L4。最终训练和算子检查在 M4 完成。此前已运行十个 MPS 的 C 对照。L4 获配后按 [完整配对约定](evidence/allocation.json) 安排主结果。索引 0 的两个档位各五臂使用 MPS，索引 1–5 的所有臂在 L4 独立执行，另外八个先行 C 作业保存在 hardware_mps。每台机器各自装配名义投影。额外 MPS 结果在所有主预测封存后独立报告。

先在仓库根、使用默认数值目录按下列方式生成云端输入。面板包只含名义公共设计与合法观测键、冻结模型及代码，压力包只提供合法的 y、sigma、snr。两包在云端同一项目根解开，不放入本地评分器或真值数据。命令按本机和云端分为两组。

~~~bash
"$PY" "$U/cloud.py" pack pmrun_ood.zip --split ood
"$PY" "$U/cloud.py" pack pmrun_panel.zip --split panel
nice -n 19 "$PY" "$U/queue_jobs.py" --indices 0 --arms C,INIT,A,CAL,RAW --fraction .40
~~~

~~~bash
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
python3 -u "$U/cloud_batch.py" ood cuda 0,1,2,3,4 "$PWD/pmout_ood.zip"
python3 -u "$U/cloud_batch.py" panel cuda 1,2,3,4,5 "$PWD/pmout_panel.zip"
~~~

回传的两包只在本机执行以下接收程序。其后先执行压力评分、主面板封存，再进行离线复算。接收目录有完整同名结果时程序会跳过该文件，应确保索引 1–5 的先行 MPS 控制已移到独立附表目录。

~~~bash
"$PY" "$U/cloud.py" receive pmout_ood.zip --split ood --tag pressure
"$PY" "$U/cloud.py" receive pmout_panel.zip --split panel
~~~

在独立验证样本 0004 上，分别以 [MPS](evidence/checks.json) 和 [L4](evidence/cuda_fields.json) 检验了 16 个开路右端的探头复用、18 右端直接读出、全 Schur 解、中心差分和实内积对偶关系。可在各自机器导入 checks.field_check 后，分别以 mps 或 cuda 为参数重放。该检查使用独立开发样本的合法测量与材料，验证目录独立于正式成像目录。归档支持在不重新申请云算力的情况下复查已算出的结果和开发轨迹。

另有十个同机复核作业。将相同面板输入解开到一个新的独立目录，在相同 L4 上运行下列第一行，回传后在本机运行第二行。重放完整存档时使用开头的复算指令即可。

~~~bash
python3 -u "$U/cloud_batch.py" panel cuda 0 "$PWD/pmout_supp.zip"
"$PY" "$U/supplement.py" receive pmout_supp.zip
~~~

[supplement.py](supplement.py) 的 audit 步骤检查额外八个 MPS 和十个 L4 作业。主表与附表的全波输出全部准备好后，再依次运行 audit、seal.py 和离线脚本。若在新目录只复算主实验，跳过引用硬件补充的命令。[主面板运行时间](evidence/ledger.csv)、[同一 L4 复核](evidence/cuda_summary.csv)、[先行 MPS 的设备差](evidence/hardware.csv)、[新增作业成本](evidence/additional_jobs.csv) 应分开读取。另列 [冷启动进程时间](evidence/dispatch.csv)，按云端进程外的墙钟记录，含解释器、模块导入和所有额外读出，不含远端资源申请与传输等待。

## 封存后的复波解释

[误差分解脚本](residuals.py) 仅用于离线评分。以存档内的 24³ 真值开路矩阵分别连接标称与实际端接，重建 H1、H2。检查容差复算结果和两档标准噪声，逐通道相减并保存[复残差三项与交叉项](evidence/residual_sources.csv)。nominal_gt 是给定真实材料、采用名义负载的对照，不是可实施的在线预测。汇总表按每列六件中位数读，分解不参与推理。

反投影装配时间以 [M4](evidence/bps.json) 和 [L4](evidence/bps_cuda.json) 为准。[冷进程汇总](evidence/dispatch.csv) 是云端母进程读数。归档不含云端连接目录，重评分沿用该表，不重新计量初次云端执行。原始封存与计分时间见 [执行记录](evidence/execution.json)。
