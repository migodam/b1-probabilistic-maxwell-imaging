# 复现和交接

已完成的结果是三维固定强球 24 臂、TE 已曝光锐边固定材料复算、同一已曝光三维材料的 384 条条件采集目录记录与相应数学分析。新增 OOD 母体和盲反演尚未执行。新的三维共享界面状态仍需实现并通过固定材料闸门；锐边 TE 的 0.397 是原清洁波偏差按训练噪声 RMS 归一。

- [主报告](REPORT_ZH.md)给导数、弱一致性、剖面 OED 与误差证书。
- [锐边 TE](te_report_ZH.md)给固定弱式消融、完整联合切线和参考噪声口径。
- [三维条件采集](oed_REPORT_ZH.md)给全集图、独立方向下界和结构／色散反例。
- [最小盲测协议](PROTOCOL_ZH.md)冻结后续新母体主比较、停止和学习闸门。
- [现有 B1 仓库复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/interface-oed-20261207)包含开发复算所需的已曝光数据、源文件和数组。

## 回放

从项目根或复现包解压根运行。`INTERFACE_OED_PY` 选择 TE／强球环境，`INTERFACE_OED_SPECTRUM_PY` 选择 OED 环境。若变量未设则走当前 `python3`。

```bash
sh research/interface_oed_20261207/reproduce.sh sphere
sh research/interface_oed_20261207/reproduce.sh te
sh research/interface_oed_20261207/reproduce.sh oed
sh research/interface_oed_20261207/reproduce.sh replay
```

固定材料运行使用了 Python 3.13 的现有项目环境。OED 实际独立重放用 Python 3.12、NumPy 1.26.4、SciPy 1.13.1、Matplotlib 3.9.4 与单线程 OpenBLAS。`replay` 只用已经保存的切线，不调用 Maxwell。新输出写到 `.artifacts/interface_oed_20261207/reproduction`。TE 工作状态和新增图按其源入口写入本轮目录。计算机、稀疏求解器、BLAS 与缓存可影响墙钟，材料和谱应按数值容差对照。

## 接续顺序

先用均匀层与同一强球拆分体相传播、近区和接口迹。三维固定母网保留几何，两侧共享 \(H(\operatorname{curl})\) 迹的装配及导数按主报告。若达不到 \(2\sigma\)，停止盲反演。候选高频优先级只适用于冻结跨频材料关系的开发实验。实采前先查可达探头、噪声协方差和标定扫描成本。统一五锚、同孔径等成本和真正新物理块的比较合同。TE 已有的独立参考差为 \(0.218\sigma_{\rm train}\)，做严格收敛前应提供更准的独立参考。
