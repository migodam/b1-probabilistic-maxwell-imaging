# 36 源 Austria 的长细级复算

主试验的最后几个原物理审计显示，固定 480 步处电流仍在更新。只查看了训练回执和步长统计。封存前固定最高对比度、最高源数和原半环设计的单一观测作为延长敏感性分析，使用全部五个初值和四臂。前两级仍为 120/120 步，细级从 240 延长到 960 步，保留同一个选解准则及审计间隔。单臂超时仍按 120 秒记录。

复算从共同物理初值重放完整前缀，以保留细级的 PR 历史。对照相同的 480 步审计数组，再比较 1,200 步所选材料和端口。这个单形状延长用于区分短预算排序和较长预算排序。主要成像表仍使用原 480 步合同。

~~~bash
CASE=austria_eps7p0__half180__s36
"$PY" -B "$TRACK/run_track3.py" --domain synthetic --only "$CASE" --workers 2 +  --out "$TRACK/runs_long" --steps 120 120 960
"$PY" -B "$TRACK/seal_runs.py" --domain synthetic --only "$CASE" --total-steps 1200 +  --runs "$TRACK/runs_long" --out "$TRACK/LONG_PREDICTION_SEAL.json"
"$PY" -B "$TRACK/score_track3.py" --domain synthetic --only "$CASE" --workers 2 +  --runs "$TRACK/runs_long" --seal "$TRACK/LONG_PREDICTION_SEAL.json" --out "$TRACK/scores_long"
~~~
