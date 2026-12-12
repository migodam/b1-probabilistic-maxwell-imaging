# P6-v2 研究交接与复现

[主报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [冻结及曝光顺序](FREEZE_ZH.md) · [逐件切片](explore.html) · [固定版代码](https://github.com/migodam/b1-probabilistic-maxwell-imaging/tree/pm-ext-p6-v2-mom-tcm-codesign-20261212/research/pm_ext_p6_v2_mom_tcm_codesign_20261212) · [完整复算包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-ext-p6-v2-mom-tcm-codesign-20261212)

## 如何接续结论

1. 主张限于合成全波验证。旧件 pmpc09_3d_01 至 06 上，双等回波、相同驻留、共同隐藏及带外读出下，主动带调位 M 和调位加相对转角 R 对原三态 F 均四项同胜 6/6。只重调原腔 T 亦为 6/6。M、R 对同样可编程的 T 分别为 2/6 和 5/6。原腔仅重调时上下镜像歧义仍然存在。
2. 归因优先看 [transfer.csv](data/transfer.csv) 和[原端点诊断](diagnosis/DIAGNOSIS_ZH.md)。主动残差的迁移增益与弱场能量都要看。绝对误差须同看。04 号交叉杆在 T→R 的 H3 上反例稳定，额外检查姿态回差、馈线和逐码串抗损耗时应保留。未看到真实硬件上的噪声地板。
3. 主线金属复波未达到收敛，重新配平后仍有设计收益。非球分支使用近场十二带阵列，没有盒壁。共同形状库下 PMCHWT 的正演精度提高，六件界面全相同。若继续，优先扩大未曝光的光滑形状集合，给表面与体素相同几何优化自由度，检验是否能突破当前库的几何误差下界。
4. 这轮无待接续的求解队列。首轮的原始请求、V8 母稿和 P6 初稿保持原样。本轮原请求按原文在本地 ORIGINAL_REQUEST.md 保管。公共归档含研究合同、结果、各阶段失败和再运行入口。

## 环境和命令

推荐下载 Release 附件 `pm-ext-p6-v2-mom-tcm-codesign-20261212-replay.zip`。解压后进入本研究目录。复算包另含 44 组逐频大电流与导数文件（`modal/data/*_main_empty_????.npz` 和 `*_main_ball_????.npz`）。网页仓库保留合并谱、极点、电流轨迹、拟合端点、观测和图。脚本会在大数组存在时增加逐频全模验收。物理复算需要 C++17 编译器，设置 `CXX` 可指定。使用 Mac M4、Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1、Markdown 3.8.2。脚本设置单线程 BLAS。运行时要有足够的外置盘余量，单作业内存建议可用 2 GiB 以上。

~~~bash
cd research/pm_ext_p6_v2_mom_tcm_codesign_20261212
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHON="$VIRTUAL_ENV/bin/python"
bash reproduce.sh --verify
bash reproduce.sh --primary
~~~

- `--verify` 重算所有材料与复波分数，复核两种负载闭合、路径分解、配对胜数和模态谱。另检查[首轮诊断](diagnosis/run.py)、[特征模](modal/reproduce.sh)和[非球分支](surface/reproduce.sh)。完整包复核 54 个频率与背景组合，其中存在跨方案的共同频点。无需网络。
- `--primary` 在新目录中只复制 E 组电路和四臂的 `legal.npz`，重新装配 5³ 算子并拟合 24 个端点。四臂全部结束后才与封存数组比较。开发机独立新目录重放的材料、主动波和隐藏波最大绝对差均为 0。
- `bash reproduce.sh --full` 在新目录中使用已冻结的电路和观测来源，依次重新装配、生成、反演、重评分、执行误差分解、网格复核、图件、旧端点反事实、全模与表面分支。历史观测来自 `diagnosis/parent`，不访问原工程的暂存库。再运行 `verify.py --waves` 用原方程重算主动、全频隐藏及带外终值。分支分别实跑并统一复核，本轮没有再串行执行一遍整条 `--full`。
- `bash reproduce.sh --redesign` 从空场重新扫 A、B 数据族、优化 C 和 D 的频率姿态，最后计算 E 电路，独立于使用冻结电路的复算。不同平台可能改变近简并排序、根搜索路径或有限步终点，故将重新设计和固定电路重放分开。
- 三种计算模式的第二个参数都可指定输出父目录，默认是项目外置盘 `.artifacts` 下本任务的新目录。避免在发布目录直接运行生成程序。主线的 `paper.py`、`robustness.py`、`explore.py`、`render.py` 分别重画配对与切片、重画控制实验、生成交互页和渲染文稿。正文公式经 MathJax 显示，离线可读取 Markdown，交互图自含数据及绘图代码。

## 文件关系和计数

- [完整观测目录](data/observations.csv)共 930 条。主线 47 个采集包，每包六件，每件分主动、同频隐藏、带外三项，合计 846 条。首轮同网和原网反事实 72 条，另六件星形体训练及评分 12 条。它们是可定位的输入视图，不代表 930 个独立样本。主线六件早已有曝光，无统计训练或交叉验证。非球六件由本轮独立生成，完成封存后已公开。
- 原实验输入见 [96 条 P6 视图](kernel/data/observations.csv)。`kernel/data/parents.npz` 内的 `objects`、`names` 为编号和名称，`truth` 为旧 6³ 生成阵列，`fine` 为 12³ 母材料。8³、10³ 由后者体积重采样。12³ 生成在非零体元上做精确列裁剪。体素输入和所有真实标签限生成、离线评分与诊断。
- [固定电路](data/candidates_E.json)的 `views` 指向 [study.py](study.py) 的几何表，`rot` 是两种正交置换。各频 `circuit` 取 14 参数时表示三态电路，取 240 参数时按 20 行、物理端口 0 至 11 的顺序重排，加到公共串抗上。温度、馈线、有限开关速度或互调未模拟。
- [采集、拟合与封存](experiment.py)仅用 `legal.npz:y` 和装置配置求解。`offline.npz` 保存清洁目标、八口匹配波及空场。`oob.npz` 保存 3.6 GHz 全口与八口波。`n5_r1_l150_main.npz` 包含材料 x、主动波 s 与隐藏波 h，`_reads.npz` 是材料的带外与共同观察器读出。每个 `_scores.csv` 保留绝对 RMS、信号分母、图像指标及停因。`status=0` 为到限，`2` 为代价容差停止。
- E 组的 F 复用 D_baseline，C 的原腔和重调复用 B。新种子依次是 N1 至 N3 的固定原腔和 M，P1 至 P3 复用对应的 N 基准并补 T、R。G 为 3492 边上**独立重新配平**后的细金属组。C 的 joint、reach、detail 三个目标选出相同姿态，数值重复重放没有扩大样本量。主线 480 个端点包含这些重复核对及初始到限版本。
- [主汇总](data/primary.csv)、[单件表](data/samples.csv)、[未通过对象与删一件结果](data/paired.csv)分别按实验、编号和对照查阅。primary、half、double 表示主值、半值和双值半范数系数。fine 表示 6³ 对 8³，sharp 为 6³ 对原 12³，metal 表示新配平细金属。unseen3 是对每个旧物体取三个新噪声流的指标均值，未将任一物体当作三件。all4 再计入原流。
- 样本的全波重放见[逐臂核对](data/replayed.csv)。保存 旧终点与错误字段 是为了复查。模态分支早期 `reconT` 导出时被另一实化矩阵覆盖，已从全模电流恢复，原变量留在[旧导出](modal/data/legacy_export.npz)。非球分支复噪声门限断言加回 $\sqrt 2$ 后重放，见[更正约定](surface/AUDIT_ZH.md)。两次更正都没有重新选解。

## 发布与清理

[项目手册](../experiment_handbook/README.md)的观测、算子、错误对照已经同步。已保存各次获准发布的代码、输入、读数、时间表、失败端点和复算入口。用于加速的稠密金属矩阵、体域缓存、候选 Gram、重新编译的动态库与独立重算的重复终点可由上述命令恢复。归档结束后只清理本轮可再生副本，不动 P6、母稿、其他研究目录或历史观测。
