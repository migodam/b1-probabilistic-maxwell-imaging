# Touchstone 复算与实测输入

使用 Python 3.13。输入支持标准 Touchstone 的 RI、MA、DB、频率单位、端口顺序和正实参考阻抗。读取后归一到 50 Ω 功率波。所有相关文件使用共同频率栅格。2p 和 4p 波直接读 `.s2p` 和 `.s4p`；夹具 2n 矩阵可用整表或匹配端接的 `.s2p` 对。JSON 中相对路径从该 JSON 所在目录解析。

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python simulate.py --output results_local --examples ./touchstone_local
python series_dwell.py --output results_local/series_dwell.json
python layout_margin.py --output results_local/layout_margin.json
```

复算默认 141 点，端点 0.5 和 4 GHz。实际采集按 SOP。保存的 [Touchstone 样例](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/download/port-maxwell-hardware-bench-20261209/touchstone_examples.zip) 含 2p/4p、传统两法、常规双臂、带复核臂和 50 次循环。展开后根目录是 `touchstone`，全部为合成示例。按下列命令表征、解算、评分。

```bash
run=touchstone/n4
python bench.py characterize "$run/offline/manifest.json" "$run/offline/board.npz"
python bench.py solve "$run/regime_ii/legal/manifest.json" "$run/regime_ii/fitted"
python bench.py score "$run/regime_ii/held/manifest.json" "$run/regime_ii/score.json" --solved "$run/regime_ii/fitted"
python bench.py solve "$run/regime_ii/legal/stale.json" "$run/regime_ii/stale"
python bench.py solve "$run/regime_ii/legal/sol.json" "$run/regime_ii/sol"
python bench.py solve "$run/regime_iii/legal/manifest.json" "$run/regime_iii/fitted"
python bench.py score "$run/regime_iii/held/manifest.json" "$run/regime_iii/score.json" --solved "$run/regime_iii/fitted"
python bench.py repeat "$run/repeat/manifest.json" "$run/repeat/covariance.npz"
```

将 `n4` 改成 `n2` 处理两端口。第三串联臂的原始数据在 `n2_witness` 或 `n4_witness`，分别使用各自的离线清单与 Regime III 合法输入、留出清单。冻结条件和真实开关字见[实验合同](DESIGN_FREEZE_ZH.md)与[切换表](switch_table.csv)。

## 夹具表征清单

```json
{
  "run_type": "measured",
  "ports": 2,
  "characterization_load": "known_paired_match_at_q.s2p",
  "states": {
    "off": "board_off.s4p",
    "g": "board_g.s4p",
    "two_g": "board_two_g.s4p",
    "label": "board_label.s4p",
    "ring": "board_ring.s4p",
    "series": "board_serial.s4p"
  },
  "nominal_series_ohm": [24.9, 24.9],
  "audit_terminations": {"X_independent": "q_check.s2p"},
  "launches": ["a1_to_p1.s2p", "a2_to_p2.s2p", "b1_to_q1.s2p", "b2_to_q2.s2p"]
}
```

`launches` 的 port 1 朝外、port 2 朝内。已经在 \(p/q\) 校准面的文件可省略该项。在仪器完成 SOLT 或 TRL 后，Python 做可选的独立 launch 逆嵌，再核查互易、无源、\(\Delta Y\) 子块和留出终止。夹具顺序为 \(p_1,\ldots,p_n,q_1,\ldots,q_n\)。4p 离线某状态可以是 `.s8p`，或替换成 `{"pairs":[[1,2,"p1-p2.s2p"],[1,3,"p1-p3.s2p"]],"max_diag_spread":0.002}` 并补齐全 28 对。每对文件的 port 1、2 和升序编号一致。若驻留载荷有已测复反射，另加 `"terminations": ["term1.s1p",…,"term8.s1p"]`，顺序和物理测量口一致。代码将每口驻留载荷嵌入匹配参考、重组子矩阵并移回 50 Ω。要求某口未参与任何对时均接相同已测驻留载荷。第三臂增列 `series_witness`。若 4p 未装串联，可省略 `series` 及标称差阻。

## 解算清单

Native 读取背景五态和目标 OFF。须给 `background_bare` 才同时输出物理 DUT 的 \(\Delta U\) 和绝对 S。仅测 \(p\) 面商空间时可省略，这时输出 \(\Delta X=F_0(U_t)-F_0(U_b)\)。

```json
{
  "id": "board02_load_A_bend01",
  "method": "native",
  "characterization": "../offline/board.npz",
  "background_bare": "empty_at_q.s2p",
  "anchor_waves": {
    "off": "empty_off.s2p", "g": "empty_g.s2p", "two_g": "empty_2g.s2p",
    "label": "empty_label.s2p", "ring": "empty_ring.s2p"
  },
  "target_wave": "new_off.s2p",
  "hold_models": {
    "X1": {"state": "ring", "q_load": "addition_1_at_q.s2p"}
  }
}
```

- `downstream` 用同一目标期五态，以 `series_wave` 代替 `target_wave`。可选 `series_witness_wave`，须独立表征第三臂且记录计时。
- `stale` 给 `feed` 文件或匹配的 pair 对象，顺序先 \(m\) 后 \(p\)。给 `target_wave`，另可给在评分前独立测得的 `known_p_addition`。
- `sol` 在 stale 配置加 `"sol": [{"known":["short.s1p","open.s1p","match.s1p"],"observed":["p1short.s1p","p1open.s1p","p1match.s1p"]},…]`。每口独立三扫。跟踪根初选以弯前直通的物理相位为参考。
- `hold_models` 给加量 \(\Delta U\) 的 \(S(\Delta U)\)。它可以是换载前后从独立三端校准件提取的并联部分。空着可做未知裸负载估计。
- `repeat` 的清单用 `characterization`、`reference_anchors` 和 50 个含全部五态的 `cycles` 对象。参考五态独立于 50 次。协方差输出可经 `covariance` 输入 solve。每频点向量按 `off,g,two_g,label,ring`，每态上三角按行遍历，先实部后虚部。样本协方差保留 75%，加 25% 对角成分与 \(10^{-12}I\)。系统性表征不确定度仍需独立估计。串联可给 `series_covariance` 和 `witness_covariance` 的单态每频块。两个串联状态时两者一起给，或共同使用单位权。

## 注入位置的独立核验

`bench.py injection qc.json injection.json` 从已去嵌到 \(p\) 的真实臂 ON/OFF 波出发，核验注入 \(\Delta P\) 与终止和串臂状态无关。给 `independent_injection`，为单独 C-I 样券的“注入开减注入关”导纳换成的 `.s2p/.s4p`。`arms` 中 A、B 各含至少三件独立终止，同 ID 和同参考面。已装 C 臂也加入。例中每个省略处都用自己对应的文件。报告给两类 0.20% 比较和绝对 mS。

```json
{
  "independent_injection": "C-I_delta_as_S.s2p",
  "arms": {
    "A": {
      "X1": {"off": "A_X1_off.s2p", "on": "A_X1_on.s2p"},
      "X2": {"off": "A_X2_off.s2p", "on": "A_X2_on.s2p"},
      "X3": {"off": "A_X3_off.s2p", "on": "A_X3_on.s2p"}
    },
    "B": {
      "X1": {"off": "B_X1_off.s2p", "on": "B_X1_on.s2p"},
      "X2": {"off": "B_X2_off.s2p", "on": "B_X2_on.s2p"},
      "X3": {"off": "B_X3_off.s2p", "on": "B_X3_on.s2p"}
    }
  }
}
```

## 留出评分

```json
{
  "observed": {
    "X1": {"wave": "measured_with_X1.s2p", "zero_wave": "independent_zero.s2p"}
  },
  "bare_truth": "independently_calibrated_DUT.s2p",
  "delta_q_truth": "independent_delta.npz"
}
```

真值只交给 `score`。不带已知加量时可只提供 `bare_truth`，按独立裸 q S 评分。另可用 `bench.py delta` 读 `{"background":"empty_q.s4p","target":"position1_q.s4p"}` 输出 `independent_delta.npz`。H-4 的留出源收用冻结的互易掩码评分，输出独立真实波、拟合校正和全波对照。向 SOP 记录位置、掩码和频带，算法主分支及留出均须可追溯。

H-4 独立全波对照用 `python field_compare.py h4.json h4_result.json`，输入例中参考面全为 \(q\)。每次实物只受实际几何与网格合同约束，CSV 保存掩码、原复 S 差及复 \(\Delta U\)。

```json
{
  "measurement": {"background": "q_empty.s4p", "target": "q_object_hold.s4p"},
  "prediction": {"background": "em_empty.s4p", "target": "em_object_hold.s4p"},
  "repeat_pairs": [
    {"background": "emptyA1.s4p", "target": "emptyA2.s4p"},
    {"background": "emptyB1.s4p", "target": "emptyB2.s4p"},
    {"background": "emptyC1.s4p", "target": "emptyC2.s4p"}
  ],
  "held_channels": [[1,4],[4,1],[2,4],[4,2],[3,4],[4,3],[4,4],[1,3],[3,1]],
  "band_ghz": [[0.5,4.0]]
}
```

与解算器预测相比较时，可把目标 q 文件换成锁定的 `bare.s4p`，其余沿同一实验记录。小信号域使用独立重复噪声给逐通道权重。最多保留 \(q\) 面数据的对角协方差，网格、端口掩码和实物成对仍按 SOP 管理。

## 数学和输出

导纳乘 \(Z_0=50\,\Omega\)，阻抗除以 \(Z_0\)。板的 \(p\) 面载荷 \(L_j=F_j(U_{\rm cal})-F_0(U_{\rm cal})\)，\(F_j\) 是 2n 端口在 \(q\) 端接后的 Schur 补。互易 chart 为 \(W(X)=A+K(Q+X)^{-1}K^T\)，用两个近标量态、标号本征向量和桥相对符号做 \(O(n^3)\) 初始化。GLS 使用实测完整复 \(L_j\)。近标量结构不能稳定解标签时，齐次 SVD 后备一般为 \(O(n^6)\)，在诊断中计次。

共享馈路时 \(\Delta X=W^{-1}(W_t)\)，用已知背景和 \(F_0^{-1}\) 恢复 \(q\)。在 \(p\) 发生跳变时，chart 从目标期五态求得。下游观测为 \(X_j=F_j(U)-F_0(U)\)。以正实串联近似的主根初始化，再按真实 \(F_0,F_1\) 在原波域拟合。可堆叠物理第三臂及其解析切线。严格无源与局部满秩同时成立时仍需竞争根验证。输出 `prediction.npz`、可用时的裸 DUT Touchstone、留出预测及 `solve.json`。审计看逐频退出原因、残差、根候选、\(\sigma_{\max}\) 和条件数，保留原始波及所有失败频点。

[实测 SOP](SOP_ZH.md) · [算法核心](calibration.py) · [Touchstone 入口](bench.py) · [电路模型](circuit_twin.py)
