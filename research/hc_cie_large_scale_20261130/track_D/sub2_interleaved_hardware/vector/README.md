# D2 三维矢量复现

[三维子报告](REPORT_D2_VECTOR_ZH.md) · [冻结物理合同](FREEZE.json) · [不读真值的联合反演](invert.py) · [事后评分](score.py)

从本目录的同深度工作副本运行，以保留正式运行回执。普通 CPU 重放复用项目的 Torch、NumPy、SciPy 和 Matplotlib 环境。设置 `D2_PYTHON` 可指定已有解释器。正演需要 SRAP 的 `physics.py` 和父材料，反演需要 Track 4 的 `online.fit`，均已按项目相对路径接入。每阶段单进程、单 BLAS 线程。

```bash
./run.sh geometry.py
./run.sh figures.py --geometry-only
./run.sh simulate.py
./run.sh invert.py
./run.sh score.py
./run.sh figures.py
```

正式联合拟合的 CUDA 入口是 `cuda_runner.py`。用 `python3 stage_cuda.py` 只打包合法带噪读数、固定合同和所需原物理源码。在已授权单 GPU 临时目录解包，使用 CUDA PyTorch 运行 `python -B -u cuda_runner.py`。回收 `d2_vector_cuda_fit_results.zip` 后运行 `python3 install_results.py` 再做评分。文件清单和数组形状验证在评分前完成。模拟细网真材料、干净训练读数及留出真场都保存在独立本地路径，未进 CUDA 拟合包。
