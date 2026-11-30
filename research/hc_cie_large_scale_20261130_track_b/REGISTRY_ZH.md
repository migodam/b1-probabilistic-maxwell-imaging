# Track B 数据、算子与边界登记

这一轮为原有手册补上密角单频大方域的交叉网格观测。`data/registry.json` 记录 4 件开发与 16 件确认材料，每件有两个配对噪声档。训练观测为 `<object_id>_n05` 和 `<object_id>_n10`，对应一个独立材料和两个固定幅度的噪声视图。生成作者、背景、观测尺寸、接收半径、角度采样与合法训练文件均在登记中。[输入与每个字段](INPUT_PROTOCOL_ZH.md)

|算子|实际入口|输入与物理边界|
|---|---|---|
|原始 TM Green|`physical.py::GreenFFT`|双精度盘元、零填充、Toeplitz 卷积，物理计算采用实波数|
|精确背景|`physical.py::BackgroundSolver`|九点稀疏因子、原卷积逐 RHS 资格，可复用发射和互易接收|
|基线 Soft、VL、FBE|`run_inversion.py::global_fit`|统一零材料与实盒，原频端口资格，全域电流表示见合同|
|B1 区域分解|`run_inversion.py::block_fit`|约 2λ 交叠窗、整扫固定精确收发背景、有损窗内自由空间代理|
|B2 虚拟实验|`focus.py::tile_sources` 与 B1 共用局部读出|已测端口的四列正交源组合，原频原始端口选点，不依赖真值|
|原始物理选点和离线盲评|`score.py`|逐源资格、候选墙钟与未见角度复场，材料标签在封存后读取|

历史 0/448 与本轮密阵的角度、样本与时钟不同。0/448 代表当轮多个视图和方法的记录，独立材料为八件。大方域长度用自由空间 λ，材料半峰跨度在本轮逐对象表另列。相位障碍用真材料轴的离线负例和正例量化，粗模型差与背景回传误差各有独立重放。B1/B2 的无损原始收发与窗内有耗近似应分别引用。[历史压力试验](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/hc_cie_tap_campaign_20261130/) · [逐对象尺寸](results/object_extents.csv) · [独立窗口复核](ASTRA_DESIGN_B_ZH.md)
