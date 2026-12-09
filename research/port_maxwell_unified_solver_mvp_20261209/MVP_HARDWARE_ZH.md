# 双支柱 4 端口 VNA 首件预演

**执行裁决为 PIVOT。** 先做一块五颗 MEMS 的 2p 首件验证 Native 5+1，再让廉价三态墙通过 2.4–3.0 GHz 空夹具与反射券。真实器件全 S 参数可以估计开关对原单 PEC 反演的影响。有限壁、真实 VNA 有效动态范围、完整四端口共同 Native 5+1 与重复制造仍待台架验收。

## A　五颗 MEMS 首板与首周验收

沿用实验 4 的 2P_C 节点、五态、浮桥和独立注入。两端各装一颗分流开关和一颗桥端开关，p1 增装一颗独立注入开关。保留四颗串联臂 MEMS 的焊盘并留空。在线用固定短 50 Ω A 臂。五态为全关、50 Ω、25 Ω、25/350 Ω 标号和 50 Ω 加浮桥。24.9 Ω B 臂做成同 panel 的被动 C-S 见证件，另行表征。需要在线动态下游变档时再升到完整九颗板。 [历史节点及控制码](../port_maxwell_hardware_bench_20261209/HARDWARE_ZH.md)

| 样券 | 最少实现和核验 |
|---|---|
| C-Y | 用有见证的 0 Ω 接点在同一活性板上断开固定 A 臂，原分流和桥保持同布局。取得 p 侧全复五态差分矩阵，再变更 q 的开、短、匹配和独立耦合终端。恢复接点后及正式开始前复测传递。 |
| C-S | 同拼板 A 直通和 B-24.9 Ω 被动插入，固定参考端顺序 p1、p2、q1、q2，四口 VNA 保存全复矩阵。A 进入在线固定物理图，B 做独立负载迁移校验。 |
| 2×Thru | 复制同 panel 的双向 launch 和地孔，另加 18 mm 线及短路券。SOLT＋2×Thru 与独立失配件核对参考面。若用于 TRL，实测每点应至少有一条线避开 0°、180° 各 20°，再归一到 50 Ω。 |
| 工作板 | C-Y 和 C-S 验收后恢复 A，封存完整四端口板数据。由独立算子给出原始参考面和去嵌数据，并保持不同 q 终止所用连线可追踪。 |

四层低损耗或已控阻快板均可询价。实际叠层用板厂阻抗计算器重算 GCPW，同板券验证。ADGM1304 在 2.5 GHz 典型插损 0.26 dB、典型隔离 24 dB，1 ms 的直流接触电阻最大 2.9 Ω。模型 1.6 Ω 是依据曲线选的标称值。冷切换先停 VNA 源，再断开旧态、等待 1 ms，锁存新态。测 1/10/100/1,000/5,000 ms 驻留曲线并按最短达标档恢复激励。试测 −20 dBm，IFBW 从 1 kHz 起并按仪表噪声记录。 [ADGM1304 Rev. H](https://www.analog.com/media/en/technical-documentation/data-sheets/ADGM1304.pdf) · [原厂评估板](https://www.analog.com/media/en/technical-documentation/user-guides/EVAL-ADGM1304SDZ-UG-1441.pdf) · [公开控阻叠层](https://jlcpcb.com/impedance)

1. 首日全四口 SOLT/电子校准。独立失配件和直通的交叠复反射差 ≤0.002，已知标准的重复不确定度能分辨 0.20% 导纳迁移。
2. 先用单块到货或借用 eval 做驱动、冷切换和驻留。整板 50 次乱序循环读五态与零态；逐频最大相对偏离 ≤0.20%，0.20–0.30% 固定驻留和温度后复扫，仍 >0.30% 查布局与触点。更换 q 开、短、匹配与耦合终端后，四个非零档在 0.20% 内复现。
3. 有完整活性板后在同一弯后馈路、同三件外载比较 Stale SOLT 与 Native 5+1。前者沿用弯前映射并把同样总时长付给目标平均；后者付弯后五态及目标 OFF。按独立时钟计开关、VNA源、控制和积分。三件留出用不对称并联、RC 和浮桥 RLC，封存独立 q 面、额外加量和原始复波。要求三件在冻结频带逐点误差 <2%、无失点、通过原波无源性，Native 的中位误差至少减半。并报未校正和校正的独立 q 差分。没有整板时仅签收前两项。
4. 后续动态下游臂切换及目标期独立注入另计一次扫频。高频竞争被动根和 q 侧尾部曾在历史预演出现，低留出误差不能签收裸 q 差分。 [历史台架 SOP](../port_maxwell_hardware_bench_20261209/SOP_ZH.md) · [色散和尾部的反例](../port_maxwell_regime3_dispersive_closure_20261209/ORIGINAL_REQUEST.md)

## B　三态墙的器件和物理参考面

四个活动极化探针直连四口 VNA，另八个口使用独立三态墙卡。保留原 3D 单 PEC 12 模，真实活动索引为零起始 1、4、7、8，收缩到二口用 1、8。原镜像模型是无限 PEC 平面；首件 300×300 mm 外壁及探针必须重新测空墙、边缘、互耦和固定座位移。原中心归一对应 3.0 GHz，留频 H2 为 3.36 GHz。 [父实验端口和几何](../port_maxwell_parasitic_ceiling_break_20261209/forward.py) · [原代码和频带](../port_maxwell_parasitic_ceiling_break_20261209/design.py)

| 器件 | 原厂完整 S 数据和拓扑 | 2026-12-09 公开采购证据 |
|---|---|---|
| PE42430MLAB-Z | 100 MHz–3.0 GHz，反射式 SP3T；25°C、3.6 V，RF1/2/3 三个全 .s4p。 | DigiKey 0，标准 16 周，预计 2027-06-10 到货，单价 US$2.30；授权 RFMW 基料号页显示 16,992、US$1.40，须确认后缀与到货。 [资料](https://psemi.com/pdf/datasheets/pe42430ds.pdf) · [原厂下载](https://psemi.com/pdf/zip/PE42430_de_embed_S4P.zip) · [DigiKey](https://www.digikey.com/en/products/detail/psemi/PE42430MLAB-Z/3728590) · [RFMW](https://www.rfmw.com/products/detail/pe42430-psemi/35306/) |
| PE42440MLBB-Z | 50 MHz–3.0 GHz，反射式 SP4T；用三个 throw，第四接独立表征的 49.9 Ω，25°C、2.75 V。厂包含四态、温度和电压角。 | DigiKey 新加坡显示 59,478，10 件 S$28.80 未含 GST、工厂标准 16 周；美国页 US$2.66 单件、US$1.981×10。Mouser 显示零现货、12 月 18 日计划到仓。 [资料](https://psemi.com/wp-content/uploads/pdf/datasheets/pe42440ds.pdf) · [原厂下载](https://psemi.com/pdf/zip/112-0290-01_PE42440_S-Parameters.zip) · [DigiKey 新加坡](https://www.digikey.sg/en/products/detail/psemi/PE42440MLBB-Z/2614542) |
| PE42540G-Z | 10 Hz–8 GHz，吸收式 SP4T；厂包 25°C、3.3 V，四个全 .s5p。保留 OFF 口内部终端。 | G-Z 是公开直接替代，US$16.03，一处公开库存 685；LGBD-Z 缺货且不接受补订。只作宽带对照，八件已 US$128.24。 [资料](https://psemi.com/pdf/datasheets/pe42540ds.pdf) · [原厂下载](https://psemi.com/pdf/zip/PE42540.zip) · [DigiKey](https://www.digikey.com/en/products/detail/psemi/PE42540G-Z/6706892) |
| SKY13373-460LF、QPC6044TR13 | 前者反射式三选、标称 0.1–8 GHz，未核得完整厂包；后者吸收式四选，5 MHz–6 GHz，原厂 S 参数接口返回 429。 | Skyworks US$1.47，作为一口券。Qorvo 按 US$5.10 单件 cut tape 或 US$4.01×25，可在取得整芯复数据后比较。 [Skyworks 资料](https://www.skyworksinc.com/-/media/7297985A22204EB6BB39B7FA9C21D28A.pdf) · [Skyworks 经销](https://www.digikey.lt/en/products/detail/skyworks-solutions-inc/SKY13373-460LF/5015832) · [Qorvo 资料](https://www.qorvo.com/products/p/QPC6044) · [Qorvo 经销](https://www.digikey.com/en/products/detail/qorvo/QPC6044TR13/24611159) |

HMC241ALP3E 是 100 MHz–4 GHz **吸收式** GaAs SP4T，2.5–4 GHz 典型 1.2 dB 插损和 32 dB 隔离。新加坡 Mouser 显示 6 件可发、S$10.88。SMP1340 PIN 备选的器件证据为 100 MHz、10 mA 的 0.85 Ω 典型和 1.2 Ω 最大及 1 MHz、5 V 的 0.21 pF 典型；3 GHz 还要量偏置、封装与布局，不能沿用这些数字充作整开关。三个已模拟芯片的直接接触电阻未在所核数据表给定。匹配插损、失配、OFF 耦合和耗散已由完整复矩阵进入模拟；拟采购零件另做合法偏置下的四线/低频二端表征。 [HMC241 原厂资料](https://www.analog.com/media/en/technical-documentation/data-sheets/hmc241alp3e.pdf) · [HMC241 经销](https://www.mouser.sg/en/ProductDetail/Analog-Devices/HMC241ALP3E?qs=251aVPftrjHlm3sE7MWcug%3D%3D) · [SMP1340 资料](https://www.skyworksinc.com/-/media/SkyWorks/Documents/Products/101-200/SMP1340-Series_200051X.pdf)

端接完整开关矩阵时以 50 Ω 共口 c 和其余端 d 作闭合，$\Gamma_{\rm RFC}=S_{cc}+S_{cd}(I-\Gamma_d S_{dd})^{-1}\Gamma_d S_{dc}$。开、短和匹配的电路假设包括 0.15 pF 开口、0.35 nH 接地、49.9 Ω 负载，以及 0.30 dB 单程/31 ps 的匹配短馈线。三态电抗对照把匹配支路换成 0.70 pF。保留非选通口和全港互耦。计算进入父 Maxwell 框架前转为 −iωt 共轭约定。 [电路解与原始数据读取](hardware_switches.py)

| 3.0 GHz 原厂矩阵, 标称馈线后 | 选通插损 dB | 全部非选通口隔离 dB | 开 / 短 / 匹配 Γ | 最小间距 |
|---|---:|---:|---|---:|
| PE42430 | 0.566–0.683 | 26.95–34.63 | −0.752+0.490j / +0.614−0.416j / −0.105+0.070j | 0.771 |
| PE42440 | 0.803–0.869 | 22.48–24.33 | −0.770−0.339j / +0.737+0.172j / −0.161−0.040j | 0.678 |

首件先量一口三态复反射、选通与未选端口、温度/驻留与 50 次复位。量产前以三态最小间距 ≥0.65、幅度重复 ≤0.5%、相位 ≤2° 作为券门。若各频点不足就缩带。之后用空场四端原波和空夹具反复连接检验噪声、码字可分辨与漂移；12 秒必须按实测 VNA 时钟达到。独立留出码字和频点与材料重复性另记。材料比较同时看固定端接、ECAL/Stale 与用本组校准参数的候选。 [父实验弱耦合效应](../port_maxwell_parasitic_ceiling_break_20261209/REPORT_ZH.md)

## 一台 4 端口 VNA 的移接与周计划

先保留 VNA 的四个 m 口校准，把 1/2 到 A 板 p1/p2，3/4 到 q1/q2 做整板四矩阵券。在线 A 组用 1/2 到 p，q 后面固定三件外载，3/4 在独立复参考面上做校验。B 组移接前后复量 m 面标准，四条相位稳定线接墙的 4 活动探针，采用独立保存的墙参考和反射券。每次移接都重跑已知反射与透射件。二口 Native 源模型只校准对应二口子网。四口墙的共同串扰映射必须用真正四口五态和四参考面的共同表征验证，顺序测试可以先在同一台 VNA 完成两根支柱。 [同一参考面流程](../port_maxwell_hardware_bench_20261209/SOP_ZH.md)

| 周次 | Phase A | Phase B |
|---|---|---|
| 1 | 查现货下单门、完成一块控阻 panel 与贴装报价。用 eval 或借样完成器件驻留、隔离、噪声预检。 | 量单口券，锁 2.4–3.0 GHz 起始带，再订八口墙件。 |
| 2 | 2×Thru/C-Y/C-S、50 次重复和在位原波对比。 | 装壁、量完整空墙和固定端接、校验真实四活动口。 |
| 3 | 审核三件盲外载，再签二口原波。 | 同一 VNA 按 12 秒冻结码序对比固定与三态，交付 H1/H2 复波和实际时钟。 |

以实验室已有的 VNA、校准件、相位稳定同轴、四个活动探针头和本地加工/人工为前提，新购物料按 [逐项 BOM](MVP_HARDWARE_BOM.csv) 计算。首板五颗 R2 约 US$659.20 含 GST，其它 A 预算 US$270，墙 US$145.35，合计 US$1,074.55。再加一颗本地价备品会略超线，已有 RL7 备品或低价散件可另议。九颗本地均价约 US$1,187，只够器件。R2 公示 1,534 英国库存 3–4 个工作日，工厂标准 12 周；授权 RL7 约 25 颗 US$102.87 或 Mouser 8 颗 US$104.19。RS 铝件 S$35.03 含税，51 件异地可发。US$120 首板装配与 US$35 墙 PCBA 是报价门槛；快板厂政策自资料和物料齐备开始计，履约需订单页确认。 [新加坡 R2](https://sg.element14.com/analog-devices/adgm1304jcpz-r2/rf-switch-sp4t-14ghz-lfcsp-ep/dp/4030508) · [RL7 授权库存](https://www.trustedparts.com/en/search/ADGM1304) · [铝板](https://sg.rs-online.com/web/p/metal-sheets/0783242) · [汇率参照](https://exchangerate.dev/exchange-rates/usd-sgd) · [贴装计时](https://www.pcbway.com/assembly-capabilities.html)

## 已执行的 A 板预演

三件既有耦合 RLC 母体，2.4–3.5 GHz 共 13 点。沿用实验 4 的校准/保留波算子，按上面的五颗/固定 A 电路重新建立节点闭合。Native 用五个背景态和目标 OFF，Stale 继续用弯前 RF 图并在相同目标噪声方向上按 6 倍理想积分缩放。这里的 6 倍平均只模拟相同净积分，不替代真实 VNA 转态等时计时。各格给三独立母体的范围，表内原波与导纳百分比取每件最坏留出、最坏频点。

| 预演条件 | Native 原波误差 | Stale 原波误差 | Native 裸 q 差分误差 | 跨终止导纳变化 |
|---|---:|---:|---:|---:|
| 标称 0 fF | 0.096–0.169% | 54.48–63.23% | 0.460–0.508% | 数值舍入 |
| 2 fF 旁路 | 0.159–0.223% | 54.44–63.17% | 0.499–0.667% | 0.281–0.309% |
| 10 fF 旁路 | 0.650–0.736% | 54.27–62.93% | 1.134–1.584% | 1.421–1.563% |
| 仅触点电阻上移 0.2% | 0.097–0.167% | 54.48–63.23% | 0.461–0.507% | 0.00874% |

旁路的两个正控仍能预测外载原波，却都过不了既定的 0.20% 导纳迁移门。首件应保留不受 DUT 变化影响的共点复标准，并测独立 q 面。这一电路只改变触点电阻，不能把最后一行作为涵盖温度、馈路线、焊件和配置漂移的包络。三件所有四种条件的 13 点均得到可审计拟合；相位和损耗仍是电路模型。 [复算](hardware_phase_a.py)

补充宽带器件 PE42540 在原节点的 3.0 GHz 选通为 0.764–0.810 dB，非选通为 45.00–58.61 dB；三态为 −0.693−0.446j / +0.662+0.397j / −0.071+0.058j，最小态距 0.800。3.36 GHz 选通为 0.767–0.840 dB，非选通为 43.25–58.90 dB，三态最小间距 0.776。原厂模型在 3.0 GHz 的最大奇异值 0.97939，对称化扰动相对 0.0714%，绝对受动门未触发重截断。 [宽带厂包](https://psemi.com/pdf/zip/PE42540.zip)

## 复现入口

在 Inv_SLAM 根目录准备 Python 数值环境。A 使用原电路的 scikit-rf 2.3.0。B 复用父算子和评分，不读在线时无法获得的目标量。完整原厂 ZIP 下载到本轮 hardware/vendor，保留文件签名和扫频状态。厂包随官方链接取得，公开报告只附测算参数及校验值。

```bash
mkdir -p .artifacts/port_maxwell_unified_solver_mvp_20261209/hardware/vendor
curl --http1.1 -fL 'https://psemi.com/pdf/zip/PE42430_de_embed_S4P.zip' -o .artifacts/port_maxwell_unified_solver_mvp_20261209/hardware/vendor/PE42430.zip
curl --http1.1 -fL 'https://psemi.com/pdf/zip/112-0290-01_PE42440_S-Parameters.zip' -o .artifacts/port_maxwell_unified_solver_mvp_20261209/hardware/vendor/PE42440.zip
curl --http1.1 -fL 'https://psemi.com/pdf/zip/PE42540.zip' -o .artifacts/port_maxwell_unified_solver_mvp_20261209/hardware/vendor/PE42540.zip
python -B research/port_maxwell_unified_solver_mvp_20261209/hardware_switches.py
python -B research/port_maxwell_unified_solver_mvp_20261209/hardware_phase_a.py
python -B research/port_maxwell_unified_solver_mvp_20261209/hardware_phase_b.py acquire --devices PE42430 PE42440
python -B research/port_maxwell_unified_solver_mvp_20261209/hardware_phase_b.py replay
```

宽带、稀疏另用隔离输出目录。稀疏臂只选空夹具耦合最强的两隐藏口，另外六口实质保持 50 Ω，实际外部变化的口为 4 活动＋2 开关，12 模物理算子和相同材料盒保持。四活动下原 H2 是 3.36 GHz、独立端接码的父合同，窄带硬件严禁超规格外推；真实 PE42540 的 H2 另评分一次。该化简复现实验的量测上限与全墙的模型互耦分别登记。 [拟合和复核脚本](hardware_phase_b.py)

B 的主臂使用 6 件父级独立物体，获取端 9³、反演端 6³，复现 12 秒采集、75 dB 参考 SNR、30 个三态码字、4 个真实活动口。12 秒采集中的每源/码驻留为 88.4 ms；另有最多 12 秒在线反演时间，均保留实际终点和停机原因。目标原波和校准空场的噪声从父 k60 档复原并按各自驻留缩放。2 Ω 主控在相同 75 dB、30 码档逐复样本回放误差 $6.74\times 10^{-18}$，空场 $1.03\times10^{-17}$。在真实厂包臂上，以同份父成分误差作为负载端元件 0.5% 角，并配对注入状态相位 ±2°。拟合只看有噪训练原波、合法码字/空场和名义复载荷。仿真生成与离线评分才读封存的真材波和漂移。父 2/3.5 Ω 点的三态物理负载与原模型合同一致；除定量实物候选外，另用同终端的纯串联 2/3.5 Ω 理想反射和无馈线损耗、忽略 OFF 端接的对照追踪来源。 [父时钟与噪声合同](../port_maxwell_parasitic_ceiling_break_20261209/design.py) · [当前在线及离线脚本](hardware_phase_b.py)

秩在原离散空场与开发点测量。代数秩阈为相对最大奇异值 $10^{-10}$，热噪有效秩用父材料幅度尺度 $0.1\sqrt{216}$ 及一倍 RMS 检测门；另报剖除共同每口复漂移、包含独立开发点模型噪声地板的结果。名义靶/空场复载荷下的秩无需材料真值；实际容差和相位误差对成像的影响在盲复波与独立材料评分中体现。12 模物理空间、4 读口、8 个实际墙开关的结果不能外推到 4–6 个总口。

PE42430 和 PE42440 的额定上限 3.0 GHz。若一定要用它们的真实网络同时覆盖 H2，可选择 2.65 GHz 中心与 2.968 GHz 留频，PEC 探针、位置、孔径和试件在以空气波长固定电尺寸的前提下按长度比 3/2.65 同比例实现。该数字映射还要求理想变压器等电口与目标材料在两频间色散受控，有限金属壁、馈段有损和实际探针负载必须测得。原 3.0/3.36 GHz 的说明不借此扩大额定带。12 月 9 日起算的第三周在 12 月 30 日止，12 月 25 日为新加坡公共假日，应按到货和测试窗口实际排期。 [实验 3 几何规范](../port_maxwell_parasitic_ceiling_break_20261209/forward.py) · [新加坡节假日](https://www.mom.gov.sg/newsroom/press-releases/2025/0616-public-holidays-for-2026)

按 10 MHz 采样检查开/短/匹配券的标称三态最小间距。2.4–3.0 GHz 的 PE42430 为 0.771、PE42440 为 0.678，2.4–3.5 GHz 的 PE42540 为 0.770。它们通过本轮的标称 0.65 券门；外置焊件、布线和实测重复仍须按前述真实参考面验证。原阵在相同 75 dB 参考和 12 秒采集的历史十二活动口中位数为 Rel-L2 0.287、IoU 0.817，作为同物体的父基准，十二口热噪方向独立，拟合上限为当时的 35 秒。不能把同一数据上的墙实验当作新材料总体性能。 [父逐例结果](../port_maxwell_parasitic_ceiling_break_20261209/evidence/scored_objects.csv)

## 已执行的 B 墙预演, 4 活动＋8 开关

实测指已归档原厂台架 S 参数。材料与所有留出为复放。下表用同一 6 件独立物体的中位数，H1/H2 为相对目标增量的原复波 RMS。有效秩为剖除共同复馈路漂移、计入开发点模型噪声地板后的计数。共计 48 个在线拟合，43 个按 ftol 停止，5 个达到最大函数求值数，均按实际端点评分。各拟合墙钟为 1.69–4.70 秒，总计 124.62 秒，不包括等待独占机器或离线复核。

| 75 dB 参考、12 秒采集 | 代数秩 | 有效秩，空场 / 开发点 | Rel-L2 | IoU | H1 | H2 |
|---|---:|---:|---:|---:|---:|---:|
| 固定 50 Ω | 20 | 20 / 20 | 0.715 | 0.631 | 0.101 | 0.080 |
| 父模型 2.0 Ω 三态 | 156 | 56 / 58 | 0.613 | 0.663 | 0.075 | 0.053 |
| 父模型 3.5 Ω 三态 | 156 | 54 / 56 | 0.620 | 0.663 | 0.078 | 0.054 |
| PE42430 标称板 | 156 | 50 / 52 | 0.719 | 0.491 | 0.125 | 0.139 |
| PE42440 标称板 | 156 | 50 / 53 | 0.711 | 0.452 | 0.155 | 0.141 |
| PE42430 去额外馈线损耗 | 156 | 51 / 54 | 0.746 | 0.414 | 0.135 | 0.153 |
| PE42430 拟合忽略 OFF 端接 | 156 | 50 / 52 | 0.721 | 0.448 | 0.121 | 0.136 |
| PE42430 第三态为电抗 | 156 | 53 / 55 | 0.720 | 0.447 | 0.130 | 0.141 |

两种廉价整芯模型都突破 4 活动口的 20 维代数上限，但在这个 PEC 几何、噪声和码序下没有同时改善 IoU 和两个留出。相对固定端接，PE42430 的逐件 Rel-L2 有 5/6 改善，IoU 2/6、H1/H2 各 1/6；PE42440 为 2/6、1/6、1/6、1/6。去额外 0.30 dB 单程馈损也未恢复成像。第三态电抗提高数值有效秩而没有改善保留波。当前 **廉价墙的近全阵成像为 NO-GO**，独立券和可观测秩验证可先做。模拟未包含实际墙边、共用地、探针差和全四端本地五态补偿。 [评分和复现入口](hardware_phase_b.py)

小墙复核把空场耦合最大的 10、11 号隐藏模做成两个开关，另外六个仍保持 50 Ω。8 个冻结码字各源驻留 339.75 ms。代数秩为 42，空场/开发点有效秩 33/34。满墙 PE42540 的代数秩为 156、有效秩 50/53。二者复用同一 12 模几何，不能把小墙换成新六口结构或将其秩赋给满墙。

B 的在线空场码字共同估计每活动口复增益；这一父级前端仅校正逐口乘性漂移。A 是另一套五态全复网络映射，覆盖同一二口上的耦合。真实四口系统须在改接墙后独立核验关断泄漏和跨口串扰。ADGM1004 数据表给最大导通电阻 2.9 Ω，DigiKey 示例 183 颗、US$110.05，页面工厂标准交期 51 周；该封装、焊盘和 RF 响应与 ADGM1304 要在换件前按资料及同板券查对。这是缺货时的样券方向，现售 R2 是当前预算的主来源。 [ADGM1004 Rev. E](https://www.analog.com/media/en/technical-documentation/data-sheets/adgm1004.pdf) · [经销证据](https://www.digikey.com/en/products/detail/analog-devices-inc/ADGM1004JCPZ-RL7/8134109)

墙卡码字按器件落地。PE42430 的 (V1,V2,V3) 是 100、010、001，其他码状态未定义；在采集关断源期间切换并只在合法单选稳定后开源。它由控制脚供电，控制幅度、输出驱动能力和工作占空由源表核对。PE42440 按原厂 (V2,V1) 接 00→RF1、10→RF2、01→RF3，11→RF4 接可单独量测的匹配终端；本预演采用 2.75 V 的对应复数据。PE42540 的表采用 (V1,V2) 顺序，注意 PCB/SPI 编码确认。全卡应共享锁存和 VNA 扫描完成触发，四活跃扫描期间保持状态固定。PE42430 用四口仪器可一次获取整芯 .s4p；SP4T 共五口，依次把 RFC 和三条 RF 接入，轮换三组遗漏支路、每次给省略口以可溯源 50 Ω 终止。记录校准面与连接号，重叠子块用同一参考件复验，合成前按实测终端失配修正。安装后每口的最终判据用整墙 probe-face 的 .s1p。 [PE42430 表 5](https://psemi.com/pdf/datasheets/pe42430ds.pdf) · [PE42440 表 5](https://psemi.com/wp-content/uploads/pdf/datasheets/pe42440ds.pdf) · [PE42540 表 5](https://psemi.com/pdf/datasheets/pe42540ds.pdf)

PE42430/PE42440 的开、短、匹配分别对应原三码字的三个数字标签，原码书是按父理想端接和空夹具优化后冻结的。比较检验直接移用父码序能否在廉价器件上达到收益。器件专属空场码书、端口重新布置或校准条件改变，都属于另一合同。 [厂包与首板配对图](hardware_figures/hardware_circuits.png) · [逐频器件参数摘要](hardware_figures/switch_parameters.csv) · [B 墙逐件原表](hardware_figures/phase_b_3d_objects.csv)

### 订单、参考面和时钟的交付关口

三周以 12 月 9 日达到订单和图纸冻结为起点。先以到货可追踪的现货和整套拼板 PCBA 报价定关键路径，板厂承诺日期应使 A 板最晚在 12 月 22 日可上台。12 月 25 日假期不排新加坡到场签收。

```text
                              第 1 周             第 2 周             第 3 周
                              12/09–12/15        12/16–12/22        12/23–12/30
采购及报价门                   ███◆
同一拼板布线/DRC                 ███◆──────────► PCBA 到场
VNA 基准＋到货触点券             ░████◆
A 校准券和回位                                    █████◆
A 两口 5+1 三个留出                                    ░███◆───────► A 签收
B 金属件＋单口墙券                █████◆───────► 八墙卡和空墙 ███◆
B 四口移接/定时/盲留出                                                ████◆
```

图中 ░ 表示以到货为条件，◆ 表示签收门。采购负责人确认零件后缀、到货日和装配总价；RF 台架负责人交付带序号的 m 面 SOLT/ECal、2×Thru、Launch 和 p/q 面转移 .s4p/不确定度。PCBA 负责人交付每次改焊前后连通和参考面记录。四口 VNA 可以一次量 A 的 p1、p2、q1、q2；仅有两口 VNA 时须量 6 对、未测端维持已知复匹配，换接由同一对复参考件固定绝对复相位，重叠反射差应 ≤0.002。移到 B 时重新验证四根 m→q 的完全一致的端口编号、复群延迟和匹配，按新墙实测 50 Ω 状态确认 q 面。封存人员掌管 H1/H2 与独立外载，仅给在线拟合方码字、空场及当前目标原波。 [原台架 SOP](../port_maxwell_hardware_bench_20261209/SOP_ZH.md)

以 3 GHz 单频先量 IFBW 1 kHz、300 Hz、100 Hz 三档，每档存未平均扫描、扫频启动/结束时间和同物理状态的独立重复。以经溯源 50 Ω 波幅 1 为参考，0.10 秒驻留下重复复噪声 RMS ≤$1.78\times10^{-4}$ 才达到 75 dB，本轮 88.4 ms 目标驻留对应 ≤$1.89\times10^{-4}$，40 ms 空场驻留对应 ≤$2.81\times10^{-4}$。分别登记保持接头时热噪和重插时漂移，应用侧用误差较大的一项决定可用码数。30 码、四源、当前 6 空场的算法时钟账为 1.032 秒空场、0.240 秒载荷切换、0.120 秒源开销、10.608 秒净积分。台架要实测源切换、切换锁存、失稳 blank、独立接收同步和通信耗时；仪器没有可验证的并行收波时按顺序收波重新关账。先签单频，之后逐点/多频另计时间。铭牌动态范围不能替代按上述时长测得的有效动态范围。 [父采集时钟](../port_maxwell_parasitic_ceiling_break_20261209/design.py)

### ON 电路的定量边界

以开关 RFC 和选中支路形成二端、其余厂包端匹配。用原厂复矩阵的四个独立复值求 $B=Z_0[(1+S_{11})(1+S_{22})-S_{12}S_{21}]/(2S_{21})$。下面的 $B$ 是在厂包参考面上的 ABCD 欧姆量，还包含封装、反射与分布电气长度。另一列 $R_{\mathrm{eq,loss}}=2Z_0(|S_{21}|^{-1}-1)$ 表示只有一个串联电阻时会产生同样的匹配插损。两者均为 RF 网络的可复算等效量。理想纯串电阻 2 Ω、3.5 Ω 在 50 Ω 测试系分别对应 0.172、0.299 dB，且 $B$ 分别为 2+0j、3.5+0j Ω。原 3D 模型的理想 2/3.5 Ω 另有特定 L、C 端接，因此仍单列各自三态 Γ。

| 测量模型 | Re $B$ Ω | Im $B$ Ω | 纯串等损 $R_{\rm eq,loss}$ Ω |
|---|---:|---:|---:|
| PE42430，3.00 GHz | 4.65–5.12 | 18.18–24.03 | 6.74–8.19 |
| PE42440，3.00 GHz | 3.83–5.99 | 32.38–35.40 | 9.68–10.52 |
| PE42540，3.00 GHz | 4.15–4.91 | 39.46–42.99 | 9.20–9.78 |
| PE42540，3.36 GHz | 3.98–4.65 | 42.58–45.25 | 9.23–10.15 |

三个芯片未提供可用于这个比较的裸开关 $R_{\rm on}$ 规格。独立的原理依据是 PE42430/440 的反射性 SOI 厂商结构，以及 PE42540 非选通端吸收网络。所核的 ADGM1304 直流触点规格和 SMP1340 的有偏置 RF 电阻条件是另两种器件类别的直接证据。选择同板券时保留不同偏置、温度、去嵌入参考面、全复 ON/OFF 与接触或材料常数的区别。 [PE42430 结构与相位数据](https://psemi.com/pdf/datasheets/pe42430ds.pdf) · [PE42440 结构](https://psemi.com/wp-content/uploads/pdf/datasheets/pe42440ds.pdf) · [PE42540 内部终端](https://psemi.com/pdf/datasheets/pe42540ds.pdf) · [复值等效计算](hardware_switches.py)

宽带和稀疏两份封存合同分别建立，拟合与独立复核顺序共用 Mac 的独占锁：

```bash
hardware_output=.artifacts/port_maxwell_unified_solver_mvp_20261209/hardware
python -B research/port_maxwell_unified_solver_mvp_20261209/hardware_phase_b.py acquire --devices PE42540 --output "$hardware_output/phase_b_wide"
python -B research/port_maxwell_unified_solver_mvp_20261209/hardware_phase_b.py acquire --devices PE42440 --switched 2 --output "$hardware_output/phase_b_six"
python -B research/port_maxwell_unified_solver_mvp_20261209/hardware_phase_b.py replay --only p4_PE42540 --output "$hardware_output/phase_b_wide" --append "$hardware_output/phase_b_six" p4_PE42440
python -B research/port_maxwell_unified_solver_mvp_20261209/hardware_figures.py
```

原厂压缩包中所用的 11 个完整选通态逐频和 scikit-rf 2.3.0 独立解析结果逐项一致，参考阻抗均为 50 Ω。ABCD 和等损公式均也以理想 2.0、3.5 Ω 的合成二端口回归到输入值，2.4–3.0 GHz 器件的 3.36 GHz 调用被范围检查拒绝。 [解析和复算](hardware_switches.py)

## 补充复放结果, 宽带和六个有效外部口

| 75 dB 参考、12 秒采集 | 代数秩 / 空场及开发点有效秩 | Rel-L2 | IoU | 父合同 H1 | 父合同 H2 | 厂包同网络 H2 |
|---|---:|---:|---:|---:|---:|---:|
| PE42540，4 活动＋8 开关 | 156 / 50、53 | 0.711 | 0.484 | 0.160 | 0.122 | 0.123 |
| PE42440，4 活动＋2 开关，另六口固定 | 42 / 33、34 | 0.713 | 0.467 | 0.135 | 0.141 | 超出额定频带 |

同一 6 件沿用原完全固定 50 Ω 基线，宽带臂对该基线的 Rel-L2、IoU、H1、H2 分别胜 4、1、0、1 件，稀疏臂分别胜 2、1、0、1 件。PE42540 的 3.36 GHz 额定网络确实接入了独立留频的八个新码字。它在父合同 H2 上较全墙 PE42440 有 5/6 更低的误差，但 H1 只胜 1/6。三件宽带拟合在 45 次函数求值达到上限，三件按 ftol 停止；六件稀疏按 ftol 停止。两批合计 12 个付费端点，宽带与稀疏的实测拟合墙钟分别共 3.397、2.564 秒，进程 CPU 共 3.370、2.562 秒。主墙和补充是在本机不同负载时段跑的，使用同一停止合同，耗时不作横向速度裁决。 [宽带逐件结果](hardware_figures/phase_b_wide_objects.csv) · [六口视图逐件结果](hardware_figures/phase_b_six_objects.csv)
