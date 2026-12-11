# Fresnel 3D measured-data comparison tables

PP denotes co-polarized acquisition and TP denotes cross-polarized acquisition. Complex-wave and material scores below use acquisition masks and published nominal geometry, respectively. Every material estimate uses a 24³ grid. The 48³ forward readout uses the same material subdivided into smaller cells. The fit deadline is 210 seconds on a Tesla T4. Elapsed fit time includes work that crossed the deadline. Total elapsed time includes held-out readout.

## Publisher-processed measurements

| Target | Method | Fit PP† | Same-band TP | 5.25 GHz PP | 5.25 GHz TP | Out-of-band PP | Out-of-band TP | 48³ out-of-band TP | Contrast relative error | Nominal volume IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TwoCubes | DBIM–LM | 39.18% | 80.34% | 30.64% | 79.48% | 52.84% | 79.61% | 78.99% | 57.61% | 0.592 |
| TwoCubes | 3D FFT-CIE-I | 89.95% | 99.80% | 88.95% | 99.49% | 92.53% | 99.85% | 99.84% | 95.47% | 0.000 |
| TwoCubes | Chaumet–Belkebir CG | 51.71% | 90.30% | 44.11% | 88.18% | 63.83% | 90.71% | 90.53% | 72.06% | 0.057 |
| TwoCubes | DBIM–LM with continuation | 22.61% | 58.86% | 17.90% | 64.26% | 34.21% | 54.55% | 55.70% | 39.54% | 0.715 |
| Cylinder | DBIM–LM | 93.01% | 99.69% | 91.66% | 98.75% | 98.34% | 102.93% | 102.85% | 96.95% | 0.014 |
| Cylinder | 3D FFT-CIE-I | 99.95% | 100.03% | 99.34% | 100.02% | 100.51% | 100.20% | 100.20% | 99.67% | 0.000 |
| Cylinder | Chaumet–Belkebir CG | 94.81% | 99.98% | 91.19% | 99.45% | 101.66% | 102.13% | 102.10% | 97.51% | 0.000 |
| Cylinder | DBIM–LM with continuation | 89.85% | 99.91% | 93.56% | 99.17% | 91.07% | 104.08% | 104.34% | 97.90% | 0.080 |
| Cylinder | DBIM–LM, direct | 89.86% | 99.87% | 94.02% | 99.03% | 90.71% | 104.21% | — | 98.28% | 0.086 |
| CubeSpheres | DBIM–LM | 36.09% | 71.13% | 32.16% | 70.62% | 48.08% | 81.58% | 81.00% | 69.64% | 0.243 |
| CubeSpheres | 3D FFT-CIE-I | 89.62% | 99.48% | 88.77% | 100.01% | 93.75% | 100.11% | 100.11% | 93.89% | 0.000 |
| CubeSpheres | Chaumet–Belkebir CG | 38.73% | 74.78% | 34.98% | 74.00% | 50.30% | 84.65% | 84.01% | 70.63% | 0.208 |
| CubeSpheres | DBIM–LM with continuation | 11.59% | 48.91% | 10.41% | 52.35% | 17.74% | 54.15% | 52.97% | 62.00% | 0.414 |

## Raw total field minus empty field

| Target | Method | Fit PP† | Same-band TP | 5.25 GHz PP | 5.25 GHz TP | Out-of-band PP | Out-of-band TP | 48³ out-of-band TP | Contrast relative error | Nominal volume IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TwoCubes | DBIM–LM | 35.75% | 80.26% | 29.44% | 80.07% | 46.45% | 78.92% | — | 55.86% | 0.614 |
| TwoCubes | 3D FFT-CIE-I | 88.39% | 99.82% | 88.40% | 99.41% | 89.63% | 99.94% | — | 94.97% | 0.000 |
| TwoCubes | Chaumet–Belkebir CG | 47.27% | 89.55% | 41.68% | 87.86% | 56.96% | 89.93% | — | 70.21% | 0.123 |
| Cylinder | DBIM–LM | 95.35% | 99.63% | 88.71% | 98.20% | 96.95% | 105.15% | — | 96.92% | 0.057 |
| Cylinder | 3D FFT-CIE-I | 99.97% | 100.03% | 99.34% | 100.03% | 100.44% | 100.19% | — | 99.64% | 0.000 |
| Cylinder | Chaumet–Belkebir CG | 96.21% | 100.04% | 90.53% | 99.67% | 101.70% | 101.76% | — | 98.03% | 0.000 |
| CubeSpheres | DBIM–LM | 17.76% | 51.12% | 14.58% | 53.51% | 33.61% | 59.44% | — | 61.28% | 0.388 |
| CubeSpheres | 3D FFT-CIE-I | 88.07% | 99.34% | 88.47% | 99.96% | 92.30% | 99.76% | — | 93.58% | 0.000 |
| CubeSpheres | Chaumet–Belkebir CG | 30.73% | 69.56% | 30.52% | 70.43% | 43.73% | 79.55% | — | 68.16% | 0.290 |

## Cylinder post-exposure pose replays

| Target | Method | Fit PP† | Same-band TP | 5.25 GHz PP | 5.25 GHz TP | Out-of-band PP | Out-of-band TP | 48³ out-of-band TP | Contrast relative error | Nominal volume IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cylinder | Shifted, air init. | 90.29% | 99.84% | 97.48% | 99.21% | 91.46% | 103.80% | — | 94.45% | 0.138 |
| Cylinder | Shifted, radial init. | 93.07% | 99.92% | 93.21% | 99.01% | 98.17% | 102.99% | — | 94.02% | 0.041 |
| Cylinder | Shifted, 4 GHz bootstrap and defect repair | 63.50% | 86.89% | 69.64% | 75.10% | 101.90% | 161.17% | — | 38.80% | 0.819 |

† Fit PP is independently re-solved from the sealed material. The CSV retains both the historical receipt and the independent fit, their difference, and any incomplete tone counts.

## GPU stopping and timing

| View | Target | Method | Fit s | Total s | Active MVP | Max readout residual | Stop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| iop_processed | TwoCubes | DBIM–LM | 213.40 | 245.43 | 228,299 | 8.51e-06 | time_budget |
| iop_processed | TwoCubes | 3D FFT-CIE-I | 219.59 | 272.89 | 296,132 | 1.22e-06 | wall_limit |
| iop_processed | TwoCubes | Chaumet–Belkebir CG | 217.77 | 267.65 | 232,864 | 1.39e-06 | time_budget |
| iop_processed | TwoCubes | DBIM–LM with continuation | 210.52 | 220.67 | 698,562 | 2.70e-07 | time_budget |
| iop_processed | Cylinder | DBIM–LM | 210.58 | 241.13 | 237,326 | 3.79e-06 | time_budget |
| iop_processed | Cylinder | 3D FFT-CIE-I | 218.41 | 271.67 | 289,618 | 3.39e-06 | wall_limit |
| iop_processed | Cylinder | Chaumet–Belkebir CG | 210.75 | 264.84 | 260,508 | 2.23e-06 | time_budget |
| iop_processed | Cylinder | DBIM–LM with continuation | 210.57 | 225.73 | 520,179 | 2.98e-07 | time_budget |
| iop_processed | Cylinder | DBIM–LM, direct | 210.27 | 267.38 | 473,076 | 5.17e-07 | time_budget |
| iop_processed | CubeSpheres | DBIM–LM | 210.62 | 251.79 | 240,547 | 3.73e-06 | time_budget |
| iop_processed | CubeSpheres | 3D FFT-CIE-I | 218.36 | 273.88 | 290,154 | 4.92e-07 | wall_limit |
| iop_processed | CubeSpheres | Chaumet–Belkebir CG | 212.91 | 269.29 | 226,078 | 2.25e-06 | time_budget |
| iop_processed | CubeSpheres | DBIM–LM with continuation | 210.36 | 220.67 | 713,187 | 3.58e-07 | time_budget |
| raw_difference | TwoCubes | DBIM–LM | 210.57 | 313.68 | 276,654 | 2.21e-06 | time_budget |
| raw_difference | TwoCubes | 3D FFT-CIE-I | 219.56 | 273.19 | 295,688 | 4.75e-07 | wall_limit |
| raw_difference | TwoCubes | Chaumet–Belkebir CG | 214.96 | 272.86 | 237,690 | 3.57e-06 | time_budget |
| raw_difference | Cylinder | DBIM–LM | 216.05 | 226.73 | 216,574 | 4.43e-06 | time_budget |
| raw_difference | Cylinder | 3D FFT-CIE-I | 218.14 | 270.48 | 291,486 | 2.45e-06 | wall_limit |
| raw_difference | Cylinder | Chaumet–Belkebir CG | 212.44 | 228.13 | 229,186 | 3.73e-06 | time_budget |
| raw_difference | CubeSpheres | DBIM–LM | 214.13 | 224.79 | 207,137 | 3.39e-06 | time_budget |
| raw_difference | CubeSpheres | 3D FFT-CIE-I | 218.19 | 271.80 | 289,198 | 2.50e-06 | wall_limit |
| raw_difference | CubeSpheres | Chaumet–Belkebir CG | 210.29 | 266.57 | 205,896 | 3.62e-06 | time_budget |
| iop_processed | Cylinder | Shifted, air init. | 210.44 | 230.69 | 524,286 | 3.79e-07 | time_budget |
| iop_processed | Cylinder | Shifted, radial init. | 210.69 | 221.16 | 656,346 | 3.99e-06 | time_budget |
| iop_processed | Cylinder | Shifted, 4 GHz bootstrap and defect repair | 223.42 | 299.14 | 503,331 | 9.81e-06 | time_budget |

## Known-cylinder forward check

These are post-exposure runs using the published geometry and lossless relative permittivity 3.05. The independent CPU solve uses the same cell spacing as the equivalent grid and the original finite-distance receive geometry.

| Equivalent grid | Body axis | Pose | GHz | PP relative error | Absolute complex RMS | Residual |
| --- | --- | --- | --- | --- | --- | --- |
| 24³ | x | centered | 4.00 | 136.76% | 0.024926 | 1.03e-06 |
| 24³ | x | centered | 5.00 | 165.07% | 0.022341 | 2.98e-06 |
| 24³ | x | centered | 6.00 | 141.07% | 0.020904 | 3.78e-09 |
| 24³ | x | centered | 7.25 | 143.32% | 0.022586 | 1.90e-07 |
| 24³ | x | shifted | 4.00 | 29.83% | 0.005437 | 1.05e-06 |
| 24³ | x | shifted | 5.00 | 55.82% | 0.007555 | 2.91e-06 |
| 24³ | x | shifted | 6.00 | 80.55% | 0.011936 | 3.92e-08 |
| 24³ | x | shifted | 7.25 | 105.30% | 0.016594 | 6.22e-08 |
| 24³ | y | centered | 4.00 | 135.25% | 0.024651 | 1.01e-06 |
| 24³ | y | centered | 5.00 | 162.34% | 0.021972 | 1.76e-06 |
| 24³ | y | centered | 6.00 | 140.28% | 0.020788 | 8.52e-06 |
| 24³ | y | centered | 7.25 | 144.08% | 0.022705 | 1.91e-07 |
| 24³ | y | shifted | 4.00 | 50.92% | 0.009281 | 9.89e-07 |
| 24³ | y | shifted | 5.00 | 76.27% | 0.010322 | 2.74e-06 |
| 24³ | y | shifted | 6.00 | 91.94% | 0.013624 | 9.83e-06 |
| 24³ | y | shifted | 7.25 | 109.39% | 0.017238 | 6.29e-08 |
| 48³ | x | centered | 4.00 | 133.25% | 0.024287 | 1.08e-06 |
| 48³ | x | centered | 5.00 | 158.17% | 0.021407 | 2.79e-06 |
| 48³ | x | centered | 6.00 | 141.83% | 0.021017 | 7.51e-08 |
| 48³ | x | centered | 7.25 | 140.93% | 0.022209 | 1.33e-07 |
| 48³ | x | shifted | 4.00 | 20.04% | 0.003653 | 1.02e-06 |
| 48³ | x | shifted | 5.00 | 30.15% | 0.004080 | 2.06e-07 |
| 48³ | x | shifted | 6.00 | 40.82% | 0.006049 | 8.46e-08 |
| 48³ | x | shifted | 7.25 | 42.94% | 0.006767 | 1.97e-07 |
| 48³ | y | centered | 4.00 | 131.55% | 0.023978 | 1.06e-06 |
| 48³ | y | centered | 5.00 | 154.57% | 0.020920 | 2.92e-07 |
| 48³ | y | centered | 6.00 | 134.80% | 0.019976 | 7.40e-08 |
| 48³ | y | centered | 7.25 | 136.00% | 0.021432 | 1.33e-07 |
| 48³ | y | shifted | 4.00 | 47.15% | 0.008595 | 1.01e-06 |
| 48³ | y | shifted | 5.00 | 64.51% | 0.008730 | 1.92e-07 |
| 48³ | y | shifted | 6.00 | 82.76% | 0.012264 | 8.46e-08 |
| 48³ | y | shifted | 7.25 | 74.25% | 0.011701 | 1.97e-07 |

[Wave and per-frequency scores](evidence/d_fresnel_waves.csv) · [Material accuracy and sensitivity](evidence/d_fresnel_material.csv) · [All numerical and cost fields](evidence/d_fresnel_summary.csv)
