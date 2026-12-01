# 反演合同与复算

物理主张是，在完整读取局域外层端口且内部材料逐格局域时，直接消元或原始功率波局部剖面能否降低内部材料误差。全部 32² 格点都可取实对比度 χ∈[0,20]，初始 χ=0，同一材料盒与零空间正则。没有轮廓、真值、已知支持、留出和噪声分布以外的标签输入。只有两个 Oracle 臂读取单独封存的 d 向量。拟合功率波为 b=a(I+i C K C)，a=1/√r，C 为公开实对角馈电系数。每个定向复读数都有独立同方差 proper Gaussian 噪声，保留未经对称化的完整 r×r 观测。原始似然用单位发射矩阵能量归一的半平方 Frobenius 残差。对固定观测，此式与除以公开噪声方差的负对数似然具有同一最小点。

## 共同精确电流模型

令 κ=k²h²，J 按积分电流计，B=G_IO，G=G_II。原状态为 J=κχ(B+GJ)，端口反馈 H=BᵀJ。等面积圆盘脉冲 Green 的积分公式沿用实验手册的 R8 paper_2d_forward，除以 κ 得本轮使用的平均 Green。与造数器的 96² 正方形双平均核独立。粗网内部点与外部点之间用同单位的点中心 Green，并保留互易转置。将 G 分成自项 g₀ 和非对角卷积，令 τ=κχ/(1−κχg₀)，可按 J=τ(B+G_off J) 精确求解。对传统 CIE 的任意固定 β>0，令 γ=χ/(1+βχ)，同一精确状态也满足 J=γ[βJ+κ(B+GJ)]。作为精确等式，这两个坐标满足同一状态约束。R8 型软约束算法的 β、Fourier 维数和电流状态步会改变轨迹，因此单独运行并单列。

主比较使用批量独立 BiCGSTAB 列及有限区域零填充 FFT，使用等价自项预条件。停止后按未预条件 J−κχE 验证相对列残差，最大许可 1.6×10⁻⁷。有需要时使用同一 32² Toeplitz 核的非零材料行子系统 LU，并且把失败的迭代与 LU 一起计费。零材料准确退出。共享电流不进行 Fourier 截断。从总场 F=B+GJ 得 dH=κ Fᵀdiag(dχ)F，按互易性可用同一批场计算实梯度。此过程是精确电流约束的消元型 CIE 加 L-BFGS-B，没有有限秩 DPCS/APCS、soft state penalty 或 PR 电流步。四种公平基线与三条拟议路线共用这个材料优化器。均限制于当时已经通过物理验证的可行候选，主比较按各臂原生目标选最小值。

|臂 ID|训练目标与 d 更新|
|---|---|
|blind|原始功率波，固定名义 d|
|joint|原始功率波，χ 和缩放后的 Re/Im d 同时 L-BFGS-B，d 初始化为同一名义值|
|explicit|一次直接 K_obs⁻¹，最小化 offdiag(K_obs⁻¹+G_OO+H) 的平方残差。用观测 K 均方根奇异值的一阶标量增益换成统一功率波数量级。d 由该矩阵对角读出并投影到同一被动盒|
|oracle|原始功率波，固定封存真 d|
|implicit|对 Z=C K_obs C，矩阵残差 Z C⁻¹(diag(d)−G_OO−H)C⁻¹−I。消元为逐列复 LS 加对角被动盒投影，从不求测量 K_obs⁻¹|
|implicit_gls|先在 χ=0 计算逐列 d_ref，固定 M_scaled,ref=C⁻¹(diag(d_ref)−G_OO)C⁻¹，以右乘模型解 M_scaled,ref⁻¹修正右侧协方差。每个材料点对跨列耦合的复线性系统进行 box LS，并计算该固定协方差下的包络梯度|
|raw_profile|χ 目标用原始功率波，每次试算通过最多 5 次阻尼 GN 局部剖面 d，使用有界最小二乘与原目标下降的回溯线搜索。d 从前一合法接受材料步暖启动。记录 d 投影梯度及未充分消元次数，故为局部交替剖面及近似包络梯度|
|blind_native|固定名义 d、原始 R8 源逐列 PR、DPCS 与 Fourier APCS 电流搜索|
|oracle_native|同一原始 R8 电流搜索，固定封存真 d|

被动负载盒是 Re d∈[−.30,.30]、Im d∈[−.115,−.035]。用户所引报告的 r=n+1 完整 T 补全使用外耦合转置的零空间来读缺失对角，再作全 T 伪逆；这里欠采样 e.g. r=16 或 24、内部 n=1024。报告的严格线性全 T 补全条件在该维数下失效。显式臂忠实保留求逆去耦与非对角目标，直接在局域连续材料模型求反演。显式臂仍对未经平滑/截断的原观测求逆，记录 K_obs 条件数。两种隐式目标都另算物理预测 b 和原始得分。GLS 只在冻结参考点契合协方差，在整个优化过程中是可行 GLS 协方差近似。它从来不把相关的列独立加权来冒充完整 GLS。

## 固定负载的原 R8 算法

K₀=(diag(d)−G_OO)⁻¹ 是已知固定外层模型。按原始功率波消去外层后，有 E_eff=B K₀ C aI、G_eff=G_II+B K₀ Bᵀ、Y_eff=b−a(I+i C K₀ C)、A_eff=i C K₀ Bᵀ。若 R8 电流定义 J'=J/κ，前向卷积及观测矩阵分别乘 κ。观测误差仍在原功率波单位中的 Y_eff。Geff 使用原 FFT 加秩不超过 r 的互易项，前向和伴随都可执行。使用未改写的 R8 CIE 循环，计算 Fourier APCS 与 DPCS、Polak–Ribière 步及 χ 材料读出。DPCS 相对奇异值截断 0.01，使用 Fourier 参数 4/7/10、β=4/1/.25、原源逐列算法、每级最多 100 个电流与材料循环、逐源相对平方系数变化的平均值小于 10⁻⁶ 停止，对应原文开方后的 RMS < 10⁻³。正式经典 CIE 队列前依手册 E01 更正这一阈值。单件开发冒烟检查曾采用 R8 历史宽松平方门 10⁻³，其输出不参加正式比较。数据源权相同，内部状态各列以公开有效照明能量倒数加权。每八个循环及轮次结束按原粗网全波功率波重新审计。解析物理夹具与开发集用于代码核对，未读取正式目标或独立探头。实现历史代码目录 vendor/r8 包含八个逐字复制的源码，版本和 SHA-256 见其中 PROVENANCE.json。取用路径从本轮脚本解析，不依赖旧工作树。

## 时钟与文件格式

每臂 4.0 s 单机墙钟，内嵌 2.0 s 已付费前缀。每次用四个单线程进程，观测为调度单位。在同一观测内，各臂串行，顺序经观测 ID 散列循环轮转。主七臂与经典 CIE 两臂分批在同机运行，均为同一并发上限、线程设定和墙钟门限。macOS 自主调度核心，另保存各臂进程 CPU 时间供判断。计入臂设置、FFT、LU、局部 d、所有回溯候选、接受候选的物理审计。公共文件读入与结果序列化在臂时钟外。墙钟、独立进程 CPU、截止时失败的原子评估和每臂停止原因均保留。可提前因本臂优化器停止，不将未付费候选补入。结束时不以材料、留出或 Oracle 结果择优。最大时钟按评估边界检查，迟到的整个候选从结果池排除。

每个观测目录包含独立 .npz。四秒选中数组为 chi、d、b_pred、K_pred 和 H_pred。2 秒数组用 half_ 前缀。receipt 是 JSON 字符串，用 selected、selected_half 及 trajectory 保存选择、时间和验证见证。收到截止后若评估没有合法候选，文件只有回执。原功率波残差、各臂训练目标、状态残差、互易误差、端口平衡、投影梯度及正规化噪声能量都在相应时刻记录。写入先完成独立临时文件，再原子替换。继续运行时核对数据哈希、选项和墙钟。实际运行在本项目依赖环境执行。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
python run_inverse.py --public-dir data/public --oracle-dir data/oracle \
  --output predictions_core --workers 4 --seconds 4 --select '*' \
  --arms blind joint explicit oracle implicit implicit_gls raw_profile
python run_inverse.py --public-dir data/public --oracle-dir data/oracle \
  --output predictions_native --workers 4 --seconds 4 --select '*' \
  --arms blind_native oracle_native
python validate_inverse.py --audit inverse_implementation_audit.json
```

## 追加预算敏感性

正式评分前另冻结四个在线 ID，按公开的材料索引端点、端口数和低/中噪声配对，并包含展示材料与空环调谐压力条件。七个共用后端臂各给 12 s 墙钟，用同样的四进程、单线程配置在正式反演结束后独立重跑。比较同条件原正式已存的 2 s、4 s 与追加的 12 s，不将追加结果代入 4 s 主门槛。ID 保存在 inverse_long_budget_manifest.txt。

```sh
python run_inverse.py --public-dir data/public --oracle-dir data/oracle \
  --output predictions_long --workers 4 --seconds 12 --manifest inverse_long_budget_manifest.txt \
  --arms blind joint explicit oracle implicit implicit_gls raw_profile
```

## 原主队列的时钟审计修正

早期主队列的优化回调先检查截止，再另读时钟记录候选。两个动作之间可能跨越 4 s 边界。独立审阅按记录的实际候选时刻发现这一问题。现版本用同一时刻完成截止判断和资格记录，正式经典 CIE 与 12 s 回放均使用修正版本。对原主队列，仅处理曾选中不合格状态的条目。沿原有目标轨迹找回原时钟内的目标最优迭代，确定性重放到该步，逐步对照原有目标和原物理审计，再恢复所选数组及原已付时刻。保留原完整迟到文件、原轨迹、原两秒值、各步复算差及另列修补成本。详情见 timing_evidence/correction_report.json；复算入口为 repair_clock_admission.py。

## 粗网的辐射被动性审计

在线物理资格验证离散电流与端口平衡、互易和合法材料与负载。独立审计额外查看 S 的奇异值。圆脉冲单平均的内部 Green 虚部带有 q=2J₁(ka)/(ka)，a=h/√π，外部相互作用与内外跨块则使用点中心约定。这个混合矩阵一般没有同一个辐射 Gram 表示。事后选取审计标出的三个压力状态，保持 χ,d，给内外两个方向的 Green 乘 √q，互易反馈因而乘 q。该几何调整使辐射虚部成为正半定 J₀ Gram 的块对角缩放。实测 q=.9891313，三个固定状态的 S 最大奇异值从 1.004013、1.062760、1.023613 变到 .965350、.996352、.995735。没有重新拟合或替换封存预测；带失格标记的冻结解仍取自原粗网。命令 `python coarse_passivity_geometry_check.py --output coarse_passivity_geometry_check.json` 可从封存的 H、K、d 和公开几何复算。
