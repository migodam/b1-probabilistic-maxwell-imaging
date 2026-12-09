# 数据、复算与中断恢复

[研究报告](REPORT_ZH.md) · [理论](THEORY_ZH.md) · [冻结合同](PROTOCOL_ZH.md) · [完整复现包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209)

用项目工作树或将复现包解压到同一根目录。目录保留父轮源文件和输入的原位置。安装 [requirements.txt](requirements.txt) 中的依赖。实际运行使用 Python 3.13.13、NumPy 2.5.3、SciPy 1.18.1，并将每个求解进程的 BLAS 限为一线程。若重跑，请用独占的新输出目录；完整旧端点保留在复现包里。

## 主要资产

|路径|内容|
|---|---|
|`research/port_maxwell_highq_parasitic_20261209/config_*.json`|空场确定的探针几何、接触电阻、阻抗变压、材料外背景和被动匹配。原失败闭腔保留为 config_closed。|
|`.artifacts/.../{near,closed_modal,weak,dual,near_ref12}/contract.json`|完整对象 ID、硬件工况、驻留、实轴热噪声及材料模型地板。|
|`.artifacts/.../{near,closed_modal,weak,dual,near_ref12}/legal.npz`|每工况训练原复波、名义端接、已知空场。处于第一维的对象顺序与 objects 一致。|
|`.artifacts/.../{near,closed_modal,weak,dual,near_ref12}/sealed.npz`|原母体离散材料、实际器件容差、真实带载波、未参与训练的 H1/H2 清洁及带噪波。|
|`.artifacts/.../*/fits/`|每条件每个对象四方法端点、原波、计算收据，Virtual VNA 附阶段一全矩阵和奇异值。|
|`.artifacts/.../*/scores/predictions.npz`|封存后生成的三维材料与双留出预测数组。objects / pairs / hardware 三张表可用 verify.py 重算。|
|`.artifacts/.../link/rank_spectra.npz`|空背景和固定开发材料的实谱。rank_budget、radiative_paths、snr_thresholds、maxwell_fd 四表对应同名物理锚点和原码矩阵。|
|`.artifacts/.../bridge_*`|5+1 的合法标准与原波、校准误差、拟合和盲留出。其中每条输出只对应已列工况和物体。|
|`.artifacts/.../timing*/`|逐码波端 VGF、预装 VGF、带载增广体解、缓存波域及阻抗 Schur 的原始壁钟和因子/RHS 计数。|
|`.artifacts/.../geometry_*.{npz,json}`、`closed_modal_*.json`|不同口径的空场、12 和 14 口以及更密模态、极点、匹配元件和实际无源性。|

`pmpc09_3d_XX/<几何目录>/<条件>` 是完整观测 ID，例如 `pmpc09_3d_01/near/p4_k20_s80_r2_l1`。r 和 l 分别是 Ω 和单程馈线 dB。独立 H1/H2 为同对象的 `/h1` 与 `/h2`。父标本原始归档和暴露史见 [父轮合法输入说明](https://migodam.github.io/b1-probabilistic-maxwell-imaging/research/port_maxwell_parasitic_ceiling_break_20261209/handoff.html)。

## 从头运行

```sh
study=research/port_maxwell_highq_parasitic_20261209
out=.artifacts/port_maxwell_highq_parasitic_20261209/replay
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B "$study/theory_verify.py"
python -B "$study/window.py" all --geometry weak --profile comparison --directory "$out/weak" --workers 4
python -B "$study/window.py" all --geometry near --geometry-config "$study/config_near.json" --directory "$out/near" --workers 4
python -B "$study/window.py" all --geometry closed_modal --geometry-config "$study/config_closed_modal_dual.json" --directory "$out/closed_modal" --workers 4
python -B "$study/window.py" all --geometry dual --geometry-config "$study/config_dual.json" --profile point --directory "$out/dual" --workers 4
printf '%s\n' '{"k":20,"snr":80,"ron":2,"loss":1}' > "$out/near_spot.json"
python -B "$study/window.py" all --geometry near --geometry-config "$study/config_near.json" --directory "$out/near_ref12" --reference-n 12 --single "$out/near_spot.json" --replay --workers 4
for case in weak near closed_modal dual near_ref12; do
    python -B "$study/score_window.py" "$out/$case" --workers 4
done
python -B "$study/link_budget.py" "$out/weak" "$out/near" "$out/closed_modal" "$out/dual" --output "$out/link"
python -B "$study/verify.py" "$out/weak" "$out/near" "$out/closed_modal" "$out/dual" "$out/near_ref12" --output "$out/verification.json"
```

`window.py fit` 会按原输入自动跳过已有完整端点。每天记录墙钟可能不同。改变几何、迭代政策、数据或损耗定义须开启新目录。固定端接／全阵完全等价的检查点可用 `--prior-baselines` 复用。原第一次封闭腔的近窗负例和物理证书见数据包的 `closed/preview`、`geometry_closed_balanced_validation.*`。其几何使用 `config_closed.json`。

九点边界的加长复算使用包内 `closed_budget` 已冻结的合法子合同。将其中 `contract.json`、`legal.npz`、`sealed.npz` 和 `acquisition.json` 四个文件复制到独立目录，用 `window.py fit --max-nfev 200 --stage1-nfev 120 --workers 4 --directory <独立目录>`，随后用 `score_window.py` 重新评分。独立噪声的同一 70 dB 点使用 `closed_70_spot.json`，以 `window.py all --geometry closed_modal --geometry-config ... --single <复现包里的闭腔选点 JSON> --replay --max-nfev 200 --stage1-nfev 120 --directory <独立目录>` 从头生成及拟合。两组共用 12 秒计算上限。

空场精度、实际 12／14 端、三维材料与双留出模型复核用 `geometry_scan.py --validate-selected --geometry closed_modal_dual`。几何比较与 Q 分别用 `--closed-modal-window`、`--closed-modal-poles`、`--repaired-development`。将 `--out` 指向独立目录。

封存格点后，读取各 `scores/summary.json` 的 `bridge_choice.condition`。逐个执行：

```sh
condition=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["bridge_choice"]["condition"])' "$out/closed_modal/scores/summary.json")
python -B "$study/bridge.py" --stage all --source "$out/closed_modal" --condition "$condition" --out "$out/bridge_closed_modal"
python -B "$study/bridge.py" --stage verify --out "$out/bridge_closed_modal"
python -B "$study/timing.py" "$out/near" "$out/closed_modal" --output "$out/timing"
python -B "$study/figures.py" "$out/near" "$out/closed_modal" "$out/dual" --link "$out/link" --output "$out/figures"
```

计时在空闲机器上执行。用 `timing.py --use-best` 读取实测最佳工作点的同硬件参数。报告中的三切面以相同介电对比度色标输出，体积与误差由整个三维数组计分。注册目录按独立物体计数，码数、频率、重复热噪和硬件配置均使用原对象 ID。
