# 114 模闭腔实验的交接与复算

[主报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [交互切片](viewer.html) · [完整续研包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p2-v2-resonant-20261212) · [原研究](../HANDOFF_ZH.md)

从 Release 的 pm-p2-v2-resonant-20261212-replay.zip 解至独立工作区。保留 research 和 .artifacts 的相对路径。以下使用 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3。绘图依赖见 [requirements.txt](../requirements.txt)。物理求解和批量复评在用户级 Colab CPU 运行，Xeon 2.20 GHz，每次一个算法，线性代数单线程。小型方向检查、解析证明、表格和图可用普通 CPU。使用根目录为工作目录。

## 已封存结果的检查

只想复算主要数字时，从本目录运行 `python read_results.py` 即可。它只用 Python 标准库和公开 CSV，核对四项门限、主要配对检验、极点和轨迹的关系。独立的原数组物理回放需要完整归档。

~~~sh
P=pm_ext_p2_v2_highcontrast_fixedpoint_20261212
D="research/$P/resonance"
A=".artifacts/$P/resonance"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$D/tables.py"
python "$D/confirm_checks.py"
python "$D/selection.py"
python "$D/order_check.py"
python "$D/read_results.py"
python "$D/bounds.py"
python "$D/bright.py"
python "$D/threshold.py"
python "$D/invisible.py"
python "$D/mode_cut.py"
python "$D/parity.py"
python "$D/viewer.py"
python "$D/plots114.py"
python "$D/extra_figures.py"
python "$D/spectral_fig.py"
python "$D/cross_fig.py"
~~~

[tables.py](tables.py)先查摘要和选点。轨迹完整保存在 fits，与公开的抽稀绘图表分开。需要从材料矩重新读出所有波、积分未投影体积与算最近极点时，在归档副本执行下面的云端任务。带外和探针都在离线进程读取。每项均可独立重算。

~~~sh
for b in dev1 dev2 dev3 known ; do python "$D/grade.py" --run "$b" --cohort fixed ; done
for b in blind swaps ; do python "$D/grade.py" --run "$b" --cohort fresh ; done
python "$D/confirm.py" --score
python "$D/grade.py" --run allfreq --cohort fresh
python "$D/cross.py" --score
python "$D/stagger.py" --score
python "$D/noise.py"
python "$D/mechanism.py"
python "$D/prefix.py"
~~~

检查算子与导数可单独运行下列文件。断言模式必须开启。

~~~sh
for p in moments solid caps inverse surface lm ; do python "$D/$p.py" ; done
~~~

## 从头训练

另开空目录，复制 research 源树和 .artifacts 下该研究的 cavity 既有输入，保留 24/vault、32/vault、depth/n32_k114/legal 和 depth/n32_k114/offline。开域双格下界另需 acquisition/vault 和 acquisition/ref32/vault。不要把旧的 resonance 拟合目录放在新训练目标位置。重新设置上面的 P、D、A，执行

~~~sh
python "$D/acq_bundle.py" fixed
for b in dev1 dev2 dev3 ; do python "$D/run.py" "$b" ; done
python "$D/campaign.py"
python "$D/continuation.py"
python "$D/tail.py"
python "$D/cross.py"
python "$D/stagger.py"
~~~

先运行或补运行前述六个测试脚本，再运行表格与图件命令。重算耗时和受时间限制的前缀依赖硬件。正式任务只按原始物理残差从各自已完成的点挑选。生成器和评分器不导入拟合算法，打包驱动和拟合端共用相同路径定义。公开脚本 [pack.py](pack.py) 可以只打包求解源或附带最初固定批材料。在远端解包至空的专用目录，复用相同工作目录布局。归档中不含实例标识或凭据。

## 各批标识和状态

|运行目录|训练包|独立性与用途|
|---|---|---|
|dev1、dev2、dev3|fixed/legal 下 t03、t08、t05|三个已知 9 档开发物。原独立材料、训练波、测试波及早先评分已公开|
|blind|fresh/legal|12 个独立参数，三族混合，先冻结十臂再生成数据。主比较 SoftPort 对 DBIM|
|known|fixed/legal|三个已知几何的九个条件，十臂同机复跑|
|swaps|fresh/legal|新 12 件开封后重用原最优体素与唯一几何种子。六种互换，保守补计预热时间|
|confirm|challenge/legal|独立 10 个 12 档空心体，唯一主比较为 SoftPort 对 CIE|
|allfreq|fresh/legal|看到方向分解后，复用 12 件，体素改为全频同时起步|
|cross|challenge/legal|复验开封后交换六种成像和精修组合，并补齐第八件 4×4 对照。另作原估计的计时和重积分诊断|
|stagger|fresh 和 challenge 各自的 legal|21 件已曝光材料交换两个步骤的顺序，未重做复验 t08。两种读出来自相同上限和数据|
|post|既有端点和已封存的两批求解|体素前缀、独立重积分、方向恒等式、精确谱和八模噪声对照|

完整观测 ID 见 [observations.csv](observations.csv)，生成器、传播参数及暴露范围见 [观测说明](OBS_ZH.md) 和 [高对比复验](CONFIRM_ZH.md)。每个真值包的 24³ 与 32³ 共用噪声方向。每个拟合端点有 z、x、V。形状端点 z 是几何参数，x 是 48³ 体积分数材料，V 是预测矩。体素端点 z 与 x 相同。shape 路径可以退回体素。原波选点包括物理可行但在辅助目标线上未受理的试探，反映的是原波最优。pre_ 加序号的字段给出时间前缀或体素阶段的当选参数。stage 大于 6 为形状阶段。梯度栏在形状试探时是生成步的线性化梯度。

## 运行记录

- dev1 首次调用的评分器路径继承自导入模块，导致进入评分前退出。改为本目录后对原封存端点重新评分，未重新拟合。dev1 的封存清单只含端点，后续增加训练轨迹和几何种子记录。
- 正式启动程序首次只在打印 Python 库版本时中止，尚未生成 fresh 观测。修正运行器的版本属性后开始采集。除 campaign.py 外，[原冻结](freeze_initial.sha256)与[实际启动版本](freeze.sha256)一致。[后续合同与计算程序](secondary.sha256)、[同时起步](simultaneous.sha256)、[复验互换](cross.sha256)和[顺序](order.sha256)单列。训练和评分同一文件系统下分进程和按字段隔离，属于可追溯的研究级封存，未声称第三方保管。
- 只有独立物体进入配对计数。原始实验、九个已知条件、12 件新形状、10 件重复压力测试、八模方向控制及两件实物分别报告。跨组不合并显著性。

