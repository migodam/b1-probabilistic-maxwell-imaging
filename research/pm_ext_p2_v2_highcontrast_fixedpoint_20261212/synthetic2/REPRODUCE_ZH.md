# 开域细网反演复算

[分报告](REPORT_ZH.md) · [交接](HANDOFF_ZH.md) · [正式冻结](FREEZE_ZH.md) · [公开文件列表](release_whitelist.json)

在完整复现包的项目根运行。已存档证据直接用于离线核验时，无需重新拟合。下文用 P 表示项目名，S 表示本轮源码，A 为该分支的独立产物目录。计算环境是 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、PyTorch 2.14.1+cu130，云端为 NVIDIA L4 23,034 MiB、驱动 580.82.07。独立复数双精度电流检查另用 CuPy。作图用 Matplotlib 和 scikit-image。离线评分导入母模型模块，安装 CPU 版 PyTorch 即可。

## 直接检查与离线复算

~~~sh
P=pm_ext_p2_v2_highcontrast_fixedpoint_20261212
S=research/$P/synthetic2
A=.artifacts/$P/synthetic2
python "$S/check_release.py"
python "$S/verify_weight.py"
python "$S/regrid.py" test
python "$S/evaluate.py" dev
python "$S/joint.py" seal
python "$S/evaluate.py" formal
python "$S/trajectory.py"
python "$S/compare.py"
python "$S/robustness.py"
python "$S/joint.py" score
python "$S/floor.py"
python "$S/matched.py"
python "$S/readout_traces.py"
python "$S/verification.py"
python "$S/figures.py" --dev --main --body
python "$S/supplement.py"
~~~

首条命令只依赖 Python 标准库。它检查打包来源、归档内容、训练包未混入评分器或隐藏文件、正式反演源码哈希、预测封存及匹配网格读出的哈希。第二项实增广检查对照显式复辅助源和实偏差变量。第三项仅在 6³ 上复算紧支撑块消元与独立完整矩阵直接解。

evaluate.py 先核对所有文件，确认每个数组与匿名映射对应的原带噪读数完全相同，再用独立的寄生端口消元式复核所有 22³ 四频候选的训练误差。哈希、数值门和选点通过后才打开评分区。trajectory.py 从已存参数重绘每一步的材料，仅用来更新离线曲线。compare.py 将历史中位数和配对差写入本目录。robustness.py 统计同一个条件、同一估计同时优于多个历史对照的次数。matched.py 读取单独封存的复波，不能替换主预测。readout_traces.py 同时列出全部网格。verification.py 复核各臂费用、方向扰动、独立求解偏差和额外读出时长。若只复算某一批次，可单独执行对应的 evaluate.py 命令。

## 从原始合法输入重跑

请在新的目录中解压已保存的 formal.tgz。训练映射和旧评分保存在离线端，云端只需合法包。读出脚本 regrid.py 独立于拟合，下面在解压完成后另拷入。可在同一台专用工作机依次执行以下命令。

~~~sh
P=pm_ext_p2_v2_highcontrast_fixedpoint_20261212
S=research/$P/synthetic2
A=.artifacts/$P/synthetic2
ROOT=$(pwd)
mkdir -p "$A/reproduction"
cd "$A/reproduction"
tar -xzf "$ROOT/$A/formal.tgz"
cp "$ROOT/$S/regrid.py" "$S/"
python -u "$S/runner.py" formal --prefix 180
python -u "$S/assurance.py" formal --double
python -u "$S/regrid.py" formal --kind h2
python -u "$S/regrid.py" formal --grid 12 16 --kind h2 h1
python -u "$S/regrid.py" formal --kind h1
~~~

runner.py 按匿名编号逐件运行，记录全部几何参数、支撑数、阶段、步长、信赖比、校正强度、四频原网络、逐列场残差和已付时间。按对象轮转方法顺序。每件完成后生成一次性传输包。全体结束后，目录中的 sealed.json 对 runs 和 predictions 的所有文件作 SHA256 登记。若某条路径被打断，可在同一目录重启，保留同源同观测的完整分支。重新计时需要空目录。

assurance.py 验证三族几何切线，固定锚点改变局部权重，另用不同自由度排列与双精度电流方程复核三件。regrid.py 只用已封存参数和名义码，在 24³ 和 32³ 做额外读出。标签和实际器件误差不随包传入。

从线上收回新目录中的 formal/runs、formal/predictions、formal/sealed.json、formal/assurance.json、formal/replay.json 和 formal/readout。将它们放进离线项目的独立副本，维持同一相对路径。用第一节命令复算，跳过只核对原发行哈希的 check_release.py。设备、浮点库和调度可能改变时限内的最后一个点，归档时刻的哈希只用于原实验。

## 开发历史

开发包 dev.tgz 在新的目录解压，运行 `python -u "$S/runner.py" dev --arms Geom-LM Mesh-Port` 可从头复跑。原开发在第一件训练完成后因预测初始化遗漏而中断，同一训练包的旧副本 dev_first.tgz、当时日志与最早启动故障包 start_error.tgz 均保留。bench.tgz 用于标定，可解压后运行 `python -u "$S/grid.py"`。

若从上游观测重新组包，在独立副本中运行 `python "$S/bundle.py" --tag formal` 或追加 `--dev` 并另用 dev 标签。匿名映射与原文件哈希在同名 mapping.json 结尾的文件中，保留在评分端。打包时间可能改变外层压缩包哈希，内部源码和匿名观测逐项核对。
