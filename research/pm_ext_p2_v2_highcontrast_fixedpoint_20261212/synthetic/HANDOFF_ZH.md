# 开域三维反演交接

[分报告](REPORT_ZH.md) · [项目交接](../HANDOFF_ZH.md) · [复算命令](REPRODUCE_ZH.md) · [发布白名单](release_whitelist.json)

2026 年 12 月 12 日。三维反演全部完成并收回。训练只向独立 L4 作业提供四频合法波、空系统和源码，评分与原始真值分离。开封前开发用过 shell_e09 与 hollow_e09。正式新条件七个，都已参与本次评分。后续利用这轮结果作改动时要把这七个条件记为已经曝光。

## 已完成的证据

| 位置 | 内容 | 核验 |
|---|---|---|
| dev1 至 dev4 | 体素原型、形态、修正体素、16³ 交叉复核 | [四轮记录](DEVELOPMENT_ZH.md)与[历史归档](dev_archive.json) |
| formal | 9 × 8 主轨迹、288 份预测，含四个预算 | [432 个文件](formal/sealed.json) |
| cross16 | 同一三种形态臂另做 9 × 3 条 16³ 路径，27 份预测 | [81 个文件](cross16/sealed.json) |
| mechanism.csv | 18 个四频锚点各做五类反事实更新 | [逐件结果](mechanism.csv) |
| held_audit.csv | 九件 Shape-Port 与两件开发 DBIM-LM 的独立双精度重放 | [逐件结果](held_audit.csv) |

两份正式清单的 SHA256 分别为

- formal 取 `8f23b09caf7c94823e19bd2ac77de5c76ae6b797762acae1d933183e07b5bce1`。
- cross16 取 `750a80d6c180c782ee88fbccb66ef16cd254695d07a6fc910f0c73758d7b23ef`。

[训练时原冻结快照](FORMAL_SNAPSHOT_ZH.md)与[含勘误的冻结记录](FORMAL_FREEZE_ZH.md)区别仅在 dev4 清单命令未展开的登记补注。训练代码和选点未改。主训练首件 gap_e06，末件 gap_e09，按材料轮转方法顺序。两件开发也以正式版本重跑。三角 Gram 实现错误只影响 dev1 的两个波臂，保留错误源包。最终选择原目标重算最大相对差 $1.33\times 10^{-7}$。

## 恢复和延伸

在解压后的项目根运行 `python research/pm_ext_p2_v2_highcontrast_fixedpoint_20261212/synthetic/check_release.py`，只需 Python 标准库。检查 619 个列入白名单的归档文件、六份封存和正式合法包的源文件。外部依赖除白名单列出的母实现，还需同级 acquisition 的 legal、vault 及 ref32 的同名目录。离线评分需 CPU 版 PyTorch 和[项目依赖](../requirements.txt)，正式反演另需 CUDA 和 CuPy。原样评分不必重做 GPU 反演。

完整合同是主 12³、180 s、同一四频物理选点。两组匹配对开路软波均没有在新增七个条件上取得四项严格同胜。评估新增方法时应保留同形态对照与网格敏感性。50/63 个主 LM 入选分支触及迭代上限，性能排序只对冻结路径和上述预算成立。若要讨论极限解，应在独立条件上一并延长各臂，不能以本轮标签指导单件挑选停止时刻或网格。
