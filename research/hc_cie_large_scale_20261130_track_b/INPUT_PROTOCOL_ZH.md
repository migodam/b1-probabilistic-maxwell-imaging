# Track B 跨网格输入合同

本轮检验单频角度覆盖充足时，约 $2\lambda$ 的局域更新是否能穿过大电尺寸目标的相位错误分支。旧压力池主要是 12 发 × 24 收，包含共享物体、不同网格与视角，同一数据无法同时提供这里冻结的角度密度、跨网格尺度与新材料确认。因此按新材料生成数据。物理合同沿用标量 TM、自由空间背景、出射 Hankel-1 和等面积圆盘体积分离散。

## 阵列、网格与独立材料

物理方形 ROI 的外接半径为 $L/\sqrt{2}$。以 ROI 边长归一后，外接半径 $a=1/\sqrt{2}$，体积分单元的等面积圆盘半径为 $1/(n\sqrt{\pi})$，波数为 $k_0=2\pi L/\lambda$。训练采样数 $N_t,N_r$ 均严格高于 $2k_0a$ 参考计数。带噪反演的稳定性仍由完整物理问题和噪声决定。

| ROI 边长 | 粗/细方网格 | $2k_0a$ | 训练 Tx/Rx | 独立角度 Tx/Rx | 先导/确认材料 |
|---|---:|---:|---:|---:|---:|
| 4λ | 64²/128² | 35.543 | 40/48 | 12/12 | 2/5 |
| 6λ | 96²/192² | 53.315 | 56/64 | 16/16 | 2/5 |
| 8λ | 128²/256² | 71.086 | 76/80 | 20/20 | 0/6 |

训练 Tx 为模长 1 的全环平面波，波沿声明的 $d_t$ 传播，$B_t(x)=\exp(ik_0d_t\cdot x)$。Rx 在半径 $1.8L$ 的圆周接收二维散射复场。训练 Tx 从 0° 起均匀布置，训练 Rx 角格偏移 0.375 个步长。另从相对各自训练角格偏移半步的网格均匀抽取离线 Tx/Rx。未见 Tx 使用训练 Rx，未见 Rx 使用训练 Tx，另保存两者均未见的复场。留出角度及复场保存在离线文件。

先导 4 件与确认 16 件使用不同种子空间，角色、材料号、随机旋转/位移和独立横纵缩放先于结果冻结。材料涵盖分立椭圆、大闭环、大折肘、异幅矩形、双环及弯杆六个模板。物体层的结果覆盖这些模板族内的变动。内部设计峰值覆盖 $\chi=2.5$ 至 5.0，边缘按占据分数混合。相同材料的 5% 和 10% 噪声、留出角度、预算及算法条件共用对象 ID。

在模板坐标中，闭环外径约为 $0.60L\times0.50L$，主轴方向最薄壁约 $0.08L$。分立椭圆中的两个横向质心相隔约 $0.44L$，长折肘模板的横向跨度约 $0.76L$。随机变形先于网格采样，因此这些是冻结的模板尺度。

## 细网、资格与来源

细网每边为粗网的 2 倍，并独立平移 $(h_f/3,-h_f/4)$。同一冻结连续材料在细网使用 3×3 单元中点面积积分，在粗网使用 5×5 单元中点面积积分。复场先对细网独立求解源总场，再在同一组物理角度读取散射场。每个自由空间波长有 16 个粗格。对峰值介质 $\chi=5$，每个介质波长约有 6.53 个粗格与 13.06 个细格。跨网格差异作为独立证据保存。

当非零体素数 ≤2100，以复双精度直接分解精确非零支撑的原体积分系统。较大目标去掉数学上为零的支撑外体素，只在包住全部非零值的方窗作用同一原 Green。窗口外电流精确为零。沿用早先移位 Helmholtz 的四阶轴向差分作为右预条件器，并用 GCROT(m,k) 回收多个照明的 Krylov 空间。必要时执行同预条件的 GMRES。资格判断在**完整细网和完整粗网**复双精度 Green 上逐源检查 $\lVert J_t-X(B_t+GJ_t)\rVert_2/\lVert XB_t\rVert_2\le10^{-8}$。失败费用、重试和每照明残差按对象保留。

粗网评分参考重新求解同一连续形状的粗网面积平均材料，以训练和留出端口比较离散差。未留出真值前，确认的粗细差、形态及源残差明细保持在离线目录。先导 P03 的独立补充检查固定 8 个训练角，比较两套细网配准和粗网参考。

## 在线访问与复现

`data/online/<object_id>_n05.npz` 或 `..._n10.npz` 各只含一个噪声配对成员的带噪数据。键为 B、S、Y、mask、centers、radius、k0、delta、tx_angles、rx_points、metadata。metadata 为 JSON 文本，包括物理合同与观察 ID。材料、模板、峰值、种子、干净 Y 和其余角度不在该文件。所有通道均被观测。在线程序接收单一文件路径 `inputs.load_public(path)`。

5% 与 10% 使用同一单位 Frobenius 范数的独立对象圆对称复高斯方向，乘该对象干净训练端口范数与指定误差百分比。两档一同放到求解机可通过 $2Y_{05}-Y_{10}$ 导回干净读数，故**每次公开输入传输只复制一个文件**。paired、truth、heldout、forward 目录属于离线证据，确认批端点封存后方用于评分。

先导原始配对档逐字节迁入 `data/paired`，原生成回执的 `artifacts.online` SHA256 指的是迁移前的同一配对档。单档重新打包后的 SHA256 列在公共复核文件中。

命令从 Inv_SLAM 根运行。生成固定每 worker 单线程，先导之后才启动确认数据生成。此处生成与反演的费用分别记录。

```sh
track=.artifacts/hc_cie_large_scale_20261130/track_B
py=Gaussian/.venv_nn/bin/python
PYTHONDONTWRITEBYTECODE=1 "$py" -B "$track/generate.py" --part pilot --workers 2
PYTHONDONTWRITEBYTECODE=1 "$py" -B "$track/generate.py" --part confirmation --workers 2
PYTHONDONTWRITEBYTECODE=1 "$py" -B "$track/verify_inputs.py" --part all
```

本地确认生成与 Track D 两个反演队列及共享主机的训练数据准备有竞争。快照曾同时观察到 `track_D/sub2_interleaved_hardware/fresnel/invert.py --workers 3`、`track_D/sub2_interleaved_hardware/synthetic/invert.py --workers 3 --objects austria,s2d_001,s2d_002,s2d_003,s2d_004 --label mac`、`train_data.py prepare --directory train_data --views 3 --workers 2`。物理生成端点与成本回执独立于同机等预算反演。公开复核只读取在线白名单、几何与算子，不打开任何材料或留出复场。

确认组后段还与 Track B 先导反演重叠。观察到指令 `batch.py --phase pilot4 --output …/results/dev4 --config …/development.json --methods soft vl vl03 fbe b1 b2 b1zero b2random --noise .05 --seconds 26 --workers 2`。先导等墙钟解释应保留该负载条件。

源代码来自本项目 Track B，新生成观测的原作者与发生器均为本轮 Inv_SLAM。物理先例为旧 campaign `synthetic_forward.py`、`campaign_inputs.py` 和 `helmholtz_pc.py`。  [数据注册](data/registry.json) · [公共加载器](inputs.py) · [生成入口](generate.py) · [算子交叉复核](verify_inputs.py)

## 生成与复现核查

4 件先导和 16 件确认的粗细原方程均逐源合格，形成 40 档独立在线包。先导生成合计 43.27 CPU 秒。确认生成合计 617.24 CPU 秒，并行对象墙钟相加 1365.13 秒，生成日志从 11:53:41 至 12:05:27（新加坡时间，约 706 秒）。留出包和真值的归档摘要均与生成回执相符。该项档案审核未解码任何私有材料或场数组。 [生成回执核查](GENERATION_RECEIPTS_AUDIT.json) · [公开端口与 Green 核查](INPUT_VERIFICATION_all.json)

先导 P03 额外固定八个训练发射角，保留相同 192² 网格尺寸、同一连续材料和同一 3×3 中点面积积分，只把细网平移改为零。两种细网复场的相对差为 0.01080。粗网对已移位细网的差为 0.42239，对未移位细网的差为 0.42417。该先导的较大差异在消除配准平移后依然存在，涉及粗细传播与材料离散。结果不提供连续极限认证。 [端口复核](P03_UNSHIFT_DIAGNOSTIC.json) · [同角度复场](P03_UNSHIFT_PORTS.npz)

便携生成器将旧 campaign 的五个最小依赖原样取为 `generation_dependencies.py`。六个粗细网格的核、复数探针正反向作用及 FFT 计数逐元素复核一致。仅复制生成器、本地依赖和输入接口到独立目录，实际完成 B_P02 复现。两档训练包、配对包、参考材料包和独立角度留出包的数组数据逐元素一致。物理回执中 CPU 和墙钟重新测量，其余数值一致。 [便携复核回执](GENERATION_PORTABILITY.json) · [复核入口](verify_generation_portability.py)
