# Figures for Paper 1

The PDF files use a double-column width of 7.16 in. The PNG copies use 600 DPI. Report the indicated sampling and RF permissions with each panel.

## Fig. 1 · When does each calibration work?

[Vector PDF](figures/fig1_calibration.pdf) · [600 DPI PNG](figures/fig1_calibration.png) · 7.16 × 5.08 in

**Caption** Same-material raw-wave accuracy across three RF conditions on six TE and six dual-polarized single-PEC materials. Each strategy has 16 s per training frequency, including switching. The heatmaps compare predictions for a held load against its noiseless reference with material fixed. Error is in units of the 40-ms receiver RMS, taking frequency and material medians in that order. The known-network reference also knows the target-period shunt. Panel (c) shows the largest standard-deviation factor of the loaded waves with calibration uncertainty, relative to the known-map noise at the same dwell. Bare $\Delta U$ error is the relative Frobenius error in the inferred material admittance increment. Panel (d) shows the decrease in material slope with added shunt conductance.

## Fig. 2 · Which terms change the new wave predictions?

[Vector PDF](figures/fig2_physical_model.pdf) · [600 DPI PNG](figures/fig2_physical_model.png) · 7.16 × 6.10 in

**Caption** Calibration and field-model effects on distinct physical controls. (a) Paired reductions in 425-MHz wave prediction error on four open-domain 2D TM materials. Point and aperture models retain the same coupled port feedback. Diamonds give the material medians. (b) Fixed-material cross-polarized bias at $1.18 f_0$ on six TE and six single-PEC materials. The omitted vector terms are direct longitudinal propagation in TE and the cross-polarized material admittance increment in 3D. The 3D point-field sensitivity is the matched-grid aperture discrepancy referenced to the qualified aperture calculation. Horizontal marks give the material medians. (c) Three orthogonal sections through the ground-truth contrast centroid of the first registered 3D dual body. Both candidates use fixed five-state background GLS and the same DBIM–GN wall allowance under shared drift. The same physical planes and color scale [0, 7] apply to the trace of the contrast tensor divided by three.

## Fig. 3 · What can the inverse backend recover in the allotted time?

[Vector PDF](figures/fig3_backends.pdf) · [600 DPI PNG](figures/fig3_backends.png) · 7.16 × 5.75 in

**Caption** Matched backend comparison on four reference TM, five nonlinear TM, six TE and six single-PEC materials. (a) Spectral radii of the unshifted and real-shifted material operators, using the training band with the largest unshifted radius for each material. (b) Relative material error with a small horizontal marker offset to distinguish methods. (c) and (d) Deterministic complex-wave bias at held ports and the held frequency, expressed as a percentage of the true material-induced wave increment in that block. Open symbols use the known RF map and filled symbols use the fixed five-state GLS map, with identical science waves. Backend time includes method-specific basis preparation. The dashed vertical line shows the 20-s candidate selection limit.

## Fig. 4 · When does reuse save time, and which bridge layouts tolerate opens?

[Vector PDF](figures/fig4_engineering.pdf) · [600 DPI PNG](figures/fig4_engineering.png) · 7.16 × 5.28 in

**Caption** CPU costs and sign synchronization on the same TE and single-PEC materials. (a) Median paired direct-to-reuse wall time ratio across load settings, with the range over six materials per model. (b) Wall time for a forward field and exact material tangent, with separately solved receiver states or reciprocal field reuse. (c) Relative differential-admittance error after zero, one, or two diagnosed bridge opens. One phase and noise draw per material is reused across fault patterns, with a 60-dB per-entry simulated residual. Open symbols indicate multiple equally fitting sign choices. The bars extend to the worst admissible choice.

## IEEEtran insertion

Use each PDF at its native width so that the plot text keeps its designed point size. Place the figures with their first callouts and use the corresponding captions above.

```latex
\begin{figure*}[t]
  \centering
  \includegraphics{figures/fig3_backends.pdf}
  \caption{Matched backend comparison on common complex waves.}
  \label{fig:matched-port-backends}
\end{figure*}
```
