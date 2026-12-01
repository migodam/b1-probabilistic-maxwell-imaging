# 工作区接续

原目标在 `ORIGINAL_REQUEST.md`，冻结条件在 `FREEZE.md`。源码在同目录。冻结与运行数据集中在项目外置盘的 `.artifacts/base_polarization_20261202/run`。发布用同一任务下的独立工作树 `publication`，其他研究的工作树和历史资料保持各自管理。

阶段门为 `acquisition.json`、`preflight.json`、`review/fine_tangent_spectra.json`、`online_sealed.json` 和 `offline_scored.json`。配对 PLIC 仅作为前向容量补充。线上材料按训练原物理评分封存，离线才打开真值和三种留出。各阶段存在完整回执的子作业能续跑。

用 `REPRODUCE_ZH.md` 的入口重放。成稿由 `render_report.py --input 运行目录` 输出。正式图由 `figures.py --input 运行目录` 读取封存数据。手册由 `register_study.py 手册目录` 追加记录。
