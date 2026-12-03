# 两状态平方根证明

令 \(Q=(Z^{-1}+gI)^{-1}\)、\(H=Z-Q\)，其中 \(Z\) 严格正实部、\(\operatorname{Re}g\ge0\)、\(g\ne0\)。标量 \(g\) 与 \(Z\) 可交换。严格正实部在求逆下保持，因为 \(\operatorname{Herm}(A^{-1})=A^{-H}\operatorname{Herm}(A)A^{-1}\)。故 \(Q\) 也严格正实部。由 \(H=g Z^2(I+gZ)^{-1}\) 得 \(Z^2-HZ-H/g=0\)。因此
\[
 (Z+Q)^2=H^2+4H/g,\qquad
 \left(\frac{Z+Q}{2}\right)^2=H^2/4+H/g.
\]
半和严格正实部，谱在开右半平面。其平方谱不碰非正实轴，唯一主平方根就是该半和。这给出
\[
 Z=\frac{H}{2}+\left(\frac{H^2}{4}+\frac{H}{g}\right)^{1/2}_{\rm pr}.
\]
现稿附录的公式和未除以二的平方等式正确。若表述把未归一化等式赋给半和，右端缺少因子 \(1/4\)。对非均匀载荷，交换关系一般失效。取 \(g=\mathrm i\) 时，\((Z,D)=(\mathrm i/2,0)\) 和 \((-\mathrm i,3\mathrm i/2)\) 都得到两条相同观测 \((\mathrm i/2,\mathrm i)\)。严格正实部不能弱化为该无损边界。

若 \(W=(Z+Q)/2\) 的 Hermitian 部满足 \(\operatorname{Herm}W\succeq mI\)，\(m>0\)，局部平方根导数可解 Sylvester 方程 \(W\,\delta W+\delta W\,W=\delta (W^2)\)。其逆在 Frobenius 范数下至多 \(1/(2m)\)，由对 \(\delta W\) 的 Hermitian 内积取实部得到。阈值 \(m\) 接近零时，分支唯一性不提供统一的噪声稳定界。
