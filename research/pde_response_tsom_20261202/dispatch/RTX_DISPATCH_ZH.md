# Route B 的 RTX 4060 排队与回传

Mac 完成物理检查后，由主研究线程冻结 `dispatch/plan.freeze.json` 并给出第 2 层适用性回执。`xinan_routeb.py probe` 可只读查看设备、优先任务和租约文件。`validate` 复核冻结文件和输入，`prepare` 生成本地独立包。`run` 启动礼让队列，实际上传与 GPU 运算保持在同一调度入口。

## 礼让条件

1. **Carve Track 2 R02** 保持本来的训练与评估控制器。确认五个 CUDA 评估组的压缩归档均已由原控制器验证并返回。完成标志来自该控制器的 `ALL FIVE CUDA GROUPS RETURNED`。本地离线分析可以继续运行。
2. **Part 2** 复核其 r07 正式队列的结束记录和四个 r08 全源补充结果。发现仍活跃的该任务排队器或补充生产器时继续等待。
3. **已有 Route A** 按其现存 `GPU_PLAN.json` 读取每个作业的完成回执与已返回目录，再确认原调度进程退出。当前计划包括 `pilot_cuda`、`pcie_6_96`、`pcie_6_128` 和 `pcie_8_128`。
4. 三组前序条件通过后，连续两次确认计算进程和显卡均空闲。获得已有的 Route A 排队锁、Carve 共用显卡租约和 Part 2 共用显卡租约后再复验。输入上传后重新检查，Windows 启动器在每次实际启动前再核对 GPU、计算进程和受保护 Windows 命令。探测失败、无法解释的进程或缺失的前序证据均保留等待。

Route B 的任务目录为 `D:\AI\PDE_RESPONSE_TSOM_20261202\<revision>`。共享安装提供已有的 cuDSS 库，应用源码、观测和暖启动全部从 Route B 独立输入包读取。每组在 `runs/<label>` 使用自己的输出目录。传回前检查原求解器退出状态和应有输出，随后写入 `EXECUTION_COMPLETE.json`。传输失败可以重试，返回时核对任务与冻结参数一致，已成功写入的作业可以续用。Mac 返回目录为 `dispatch/returned/<revision>`，保留结果文件、原 ZIP 和单组执行回执。

## 冻结计划接口

当前窄验证使用两件独立材料。6λ 的 `part2_main_0013__6l` 分别在 96²、128² 复算，8λ 的 `part2_main_0020__8l` 在 128² 复算。每个视图有 dense、sparse 两种日程与七条方法，共 42 条。原 Part 2 单路线限额依次为 75、92、116 秒，合计分配限额 3,962 秒。实付和完成停止原因以返回收据为准。

- `schema` 使用 `route_b_gpu_v1`，`revision` 使用以小写字母开头的编号。
- `layer2_receipt` 是本轮目录内相对路径。回执具有同一 `revision` 和 `decision`，决定为 `pass` 或 `narrowed`。缩小适用范围时，`permitted_jobs` 须与实际排队标签一致，`gpu_observations` 须与 `--case` 选择和实际装包的观测一致。
- `files` 逐项列出 `.artifacts` 下的相对 `source`、压缩包内的 `destination` 和 `kind`。类型可用 `code`、`settings`、`online_observation` 和 `warm_prefix`。观测源只能来自已登记的 Part 2 在线目录。每件同时提供原 1λ 已付暖启动的 JSON 回执和 NPZ 数组。允许的观测数组只有公共元数据、拟合复场、掩码和端口索引。
- `jobs` 依序列出 `label`、`argv` 和 `expected_outputs`。参数首项是包内 Python 入口。`{output}` 由 Windows 启动器填入相应作业目录，只出现一次。`expected_outputs` 逐项填写该目录下应有的结果收据和数组相对路径。实际用到的配置与运行入口一并装包。

```sh
python3 -B .artifacts/pde_response_tsom_20261202/dispatch/xinan_routeb.py probe
python3 -B .artifacts/pde_response_tsom_20261202/dispatch/xinan_routeb.py validate
python3 -B .artifacts/pde_response_tsom_20261202/dispatch/xinan_routeb.py prepare
python3 -B -m unittest discover -s .artifacts/pde_response_tsom_20261202/dispatch -p test_xinan_routeb.py
```
