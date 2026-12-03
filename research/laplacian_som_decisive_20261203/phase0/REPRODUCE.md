# Phase 0 复现

从本目录执行。初次执行需要用户的 ZIP 或相同 SHA-256 的副本。原档提取至 `archive/`，附带清单逐文件验证。四个原始脚本在 `replay/experiments/` 的副本里执行。新审计从原 NPZ 读取观测和算子，从 replay 读取重放表。

```sh
uv venv --python 3.12 /tmp/inv-slam-laplacian-som-20261203
uv pip install --python /tmp/inv-slam-laplacian-som-20261203/bin/python -r environment-lock.txt
bash run_phase0.sh "$HOME/Downloads/Laplacian_SOM_Reproducibility.zip" /tmp/inv-slam-laplacian-som-20261203/bin/python
```

本机为 Apple Silicon macOS 26.6.2，Python 3.12.13，NumPy 2.3.5，SciPy 1.17.0，Matplotlib 3.10.8，BLAS 线程上限保持为 1。原包与新方向检查均用种子 20261203。实际各脚本墙钟时间写入 `replay/*.time`，含进程启动与图表生成。求解器轨迹保留原计时字段。

`INPUT_SHA256.txt` 保存四个用户附件的哈希，`SOURCE_SHA256.txt` 保存原始脚本和依赖文件哈希，`archive_verification.log` 是对 ZIP 内部清单的校验结果。输出 `RESULTS.json` 包含逐例审计，脚本的非零退出表示门槛未过。
