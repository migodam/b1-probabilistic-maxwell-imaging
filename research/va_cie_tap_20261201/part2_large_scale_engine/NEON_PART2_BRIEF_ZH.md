# 大电尺寸无损 VIE 与跨频材料接力

阅读同目录 `ORIGINAL_REQUEST.txt`，以及历史 Track A 的 `ASTRA_SUPPORT_SOLVE_ZH.md`、`large_helmholtz.py`、`cudss_factor.py`、`probe_low_start_frequency.py`、`replicate_one_first.py` 和已封存的 1λ 开发证据。查原始文献的 CSLP 与多频逆散射合同。

请给两个最小决定性实验。第一，支撑上缩减 Krylov 行数后，哪里还在付全域代价，哪一个可由公式精确删除，怎样在 RTX 4060 上公平测定净收益。第二，1λ 到 6λ/8λ 哪一步最可能仍然失败，给一个双方共用、可观察、不增加观测与标签的最简修复。四个 CIE 臂按原锁定可见电流和软释放配对，区分损耗作预条件与损耗进入外层同伦。用实际源码和旧反例检验结论。无需修改任何历史文件或使用 GPU。
