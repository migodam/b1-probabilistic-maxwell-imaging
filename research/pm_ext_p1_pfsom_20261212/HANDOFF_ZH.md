# PF-SOM 数据、复算与作业交接

[研究报告](REPORT_ZH.md) · [推导与反例](THEORY_ZH.md) · [固定版本与复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p1-pfsom-20261212) · [实验手册](../experiment_handbook/index.html)

本轮检验三态加载是否能把寄生电流的独立组合移入确定空间，以及这样的迁移是否压低闭腔的弱方向误差。研究入口为 research/pm_ext_p1_pfsom_20261212。母论文在本地项目的 research/port_maxwell_v6_blueprint_20261209/port_maxwell_report_v8.pdf 和 RESEARCH_REPORT_V8_ZH.md。理论第 1–5 节先于本次求解写定。三个冻结文件记录运行中的未解封补充和原因。后续增加的传播恒等式、谱归因和跨设备复核均未介入训练。

## 1　从哪些数据开始

在与该版本对应的完整项目树中，将本轮 pm-ext-p1-pfsom-20261212-replay.zip 解到项目根，保留 research/ 与 .artifacts/ 两个层级。使用单独目录做独立重跑。对 CPU、内存或 GPU 需求较大的作业优先使用独立 Colab 运行时。原始父数据按以下说明放回各自的 .artifacts/ 目录。本轮打包脚本[仅选择结果、代码与复算输入](pack.py)，不需要任何上一次远程会话。阅读 CSV、矢量图或理论无需解压数据包。

* **A 组**　[四频原包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highres-3d-20261211) 按[原交接](../port_maxwell_highres_3d_benchmark_20261211/HANDOFF_ZH.md)还原 legal、网络选择、逐码验证、轨迹、预测和离线 vault。数据族 pm_highres3d_20261211。编码、H1、H2 的逐物体完整编号保存在[逐件表](highres/evidence/scores.csv)。六件依次为 four_cubes、eccentric_core_shell、hollow_cube、two_cubes、crossed_bars、graded_shell。
* **B 组**　[高 Q 三态夹具](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209)及[灵敏度与真锚分解](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-sensitivity-nullspace-20261210)。取 pmpc09_3d_01 至 06 各自接 /closed_modal/p4_k20_s70_r2_l1 或 /near/p4_k20_s70_r2_l1。详见[依赖和重建入口](cavity/HANDOFF_ZH.md)。
* **C 组**　使用 Geffrin 与 Sabouroux 的 Institut Fresnel 实验，由[前轮接收合同](../port_maxwell_gpu_fresnel_20261207/refine/PACKETS_ZH.md)及[原审计](../port_maxwell_full_audit_remediation_20261211/D_FRESNEL_ZH.md)提供准备路径。[父轮发布包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-full-audit-20261211)与官方原始观测分开取得。主族 fresnel3d_iop2009_pp13_tp5_20261208，两件键为 fresnel3d_TwoCubes_iop_processed 和 fresnel3d_CubeSpheres_iop_processed。补充 4 GHz 掩码在手册登记为 pfsom_fresnel_angles_20261212，每件加 /pfsom/4000/train、/receiver、/source 或 /both，后三项替换路径末尾的 train。校准只用独立 TwoSpheres。详见[实测复算](fresnel/REPRODUCE_ZH.md)。

A、B 的作者与生成者均为 Inv_SLAM，继承父轮开发曝光。C 原物体、论文几何和旧端点也已曝光。新增实测角度划分是旧训练数据上的补充诊断。保留标签与留出点供封存后的独立评分，不在在线作业中打开。三组没有跨组合并检验或把同物体的重复条件当独立样本。

## 2　从封存文件复算

本机使用 Python 3.13、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2、threadpoolctl。网页脚本依赖 Python-Markdown。实测读出可选 C99 编译器加速内迭代，双精度原方程复核不变。在仓库根执行以下脚本。保留同版本父目录，特别是 A 的原评分器、B 的高 Q 和强对照依赖、C 的原网格和官方数据准备脚本。

~~~bash
D=research/pm_ext_p1_pfsom_20261212
O=.artifacts/pm_ext_p1_pfsom_20261212
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$O/mpl"
python3 "$D/highres/score_a.py"
python3 "$D/cavity/verify_saved.py"
python3 "$D/weak_path.py"
python3 "$D/fresnel/check_t4.py"
python3 "$D/fresnel/score.py"
python3 "$D/fresnel/replay_tp.py"
python3 "$D/fresnel/receiver_components.py"
python3 "$D/fresnel/tables.py"
~~~

新跑的计时会随系统负载变化。固定端点复算优先使用存档的入选时刻和材料。A 的 84 项清单包括 60 个本轮端点和 24 个历史前缀。B 的 84 个本轮端点外另有 12 个旧端点和 48 个同次数前缀。C 的主合同与角度补充各有六个材料端点，合并复波与逐频原状态残差分别保存。完整曲线、停机原因、越时与恢复都随封存记录提供。

### 原算子与图

以下的谱分解和重求解需要较多 CPU 或内存，适合在独立计算节点执行。A 的分频电流缓存是临时加速件，清理后脚本直接用封存材料重新生成同一参考面电流。A 的真锚 SVD 和 B 的本构差波恒等式都仅供离线研究。改做新估计必须先冻结合同，再隔离原预测与评分真值。

~~~bash
python3 "$D/geometry.py"
python3 "$D/highres/decompose_a.py"
python3 "$D/cavity/score.py"
python3 "$D/defect.py"
python3 "$D/figure_spectrum.py"
python3 "$D/figure_weak.py"
python3 "$D/highres/plot_a.py"
python3 "$D/cavity/plots.py"
python3 "$D/fresnel/figures.py"
python3 "$D/render.py"
~~~

## 3　从头计算和遇到时限时的处理

A 组按[冻结合同](highres/FREEZE_ZH.md)和[命令与计时](highres/SCORING_ZH.md)先运行 verify_a.py，再提取母论文轨迹前缀，运行五个方法，重新正演，写清单后评分。主运行同机单线程，先发四个工作进程。若某一件的某臂未到四频，保留本次失败记录，仅从头重跑缺项。原轮额外两进程及单进程的失败见[恢复表](highres/evidence/recovery.csv)。接续不累计失败时间作为有效预算。父轮原 fast/full 评分不与 48 秒臂混在一起。

B 组按[方法](cavity/METHOD_ZH.md)、[冻结](cavity/FREEZE_ZH.md)与[命令](cavity/HANDOFF_ZH.md)运行，按材料和夹具轮换，恢复时保留已写下的完整端点。分数只使用截止前已完成原物理审计的记录。C 组按[训练与留出](fresnel/REPRODUCE_ZH.md)运行，主臂 210 秒、额外角度臂 20 秒。各实物保持原 24³ 材料，48³ 只细分预测。中途换设备只发生在封存后的正演和核验。

### Colab 重负载入口

在本轮已封存训练材料的项目树中运行以下命令。脚本只打包原算子所需代码、合法校准、训练波、预测键、材料及其回执。父 CPU 文件只取原物理类，剔除名义几何诊断导入。包里没有官方测试复波、目标几何标签、会话状态或凭据。

~~~bash
python3 "$D/fresnel/remote_readout.py" pack inputs.zip
~~~

把 inputs.zip 放在独立 Colab 工作目录，解压后在其根目录执行以下命令。CPU 正演用 NumPy 2.x 和 SciPy，GPU 复算用匹配 CUDA 的 CuPy。可在同一台 T4 上让两项同时运行，结果文件互不覆盖。第一次调用重建两件 DBIM 各三个带外频点，另算小网算子核验和 7.25 GHz 首步精度。第二次调用对三臂和两件实物共 18 个频点使用批量双精度原方程。

~~~bash
D=research/pm_ext_p1_pfsom_20261212
python3 -B "$D/fresnel/remote_readout.py" run cpu.zip
python3 -B "$D/fresnel/t4_readout.py" gpu.zip
~~~

取回 cpu.zip 解至项目根，gpu.zip 解至 .artifacts/pm_ext_p1_pfsom_20261212/fresnel/t4/。再运行 check_t4.py 逐键比对。T4 的独立解只查跨设备差异，不替换主表。两种设备均没有根据留出观测调整材料。[运行环境](fresnel/evidence/colab_environment.json) · [复波逐频比对](fresnel/evidence/t4_check.csv)

## 4　下一轮可反驳的假设

在相同端口、电路和采集时间下，给每个电流候选加一次与状态缺陷对应的传播修正，是否能同时降低重解复波与绝对弱量？应将修正费用计入时间，以原 DBIM、原 PF 和从相同初值继续 DBIM 为对照，按未曝光物体冻结。已曝光的噪声、初值和频率只能算配对条件。本轮没有检验这种新算法。
