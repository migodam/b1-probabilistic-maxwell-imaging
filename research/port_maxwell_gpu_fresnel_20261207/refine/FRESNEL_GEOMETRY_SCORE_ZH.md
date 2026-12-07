# Fresnel 三件实物的标称形态评分

Cylinder 原冻结图的参考中心使用 $z=0$ 的读图约定。开封后只用原许可的 PP 复波估得其有效镜面对称高度为 +36.75 mm，已知名义材料按此位移后，4 GHz 全波正演误差从 133.3% 降到 20.0%。原 IoU 和新摆位下的读数各按自己的参考说明理解。 [圆柱高度诊断](CYLINDER_ZH.md)

主反演盒为轴向 (x,y,z) 的公共 160 mm 立方体，中心为扫描原点。形态评分在封存材料及复波预测后进行，参考几何来自发表的照片、示意图和尺寸。直接衡量预测能力的观测是独立留出的复波。以下材料误差反映重建和标称摆位的吻合程度，工件逐体素测量、夹具材料和准确装夹误差均没有归档真值。

| 物体 | 固定标称参考与三切面 |
|---|---|
| TwoCubes | Geffrin–Sabouroux 图 5，两个轴对齐的 25 mm 立方体在 ((0,0,50)) mm 共用一个角。按图读出下块中心 ((+12.5,-12.5,37.5)) mm，上块中心 ((-12.5,+12.5,62.5)) mm；三切面穿过下块中心。图标 $\varepsilon_r'=2.35$，正文和目录为 2.30。Chaumet–Belkebir 图 1 画出的轮廓与原图同号，其文字题注将两块的 (x,y) 符号对调。两种固定读法及 2.30 的材料敏感性分别保留。原点居中的 125 mm 盒上界 (z=62.5) mm，漏掉整个标称体积的 25%。 |
| Cylinder | Geffrin–Sabouroux 图 6 的圆柱轴与图中 (x) 平行，长与直径均为 80 mm，$\varepsilon_r'=3.05$。图未给中心坐标数字，按原点居中，和 Chaumet–Belkebir 图 8 的过原点切面一致。后者画的是沿 (y) 的长轴，故另报固定 (y) 轴参考，只把它作为坐标约定敏感性。三切面经过原点。 |
| CubeSpheres | Geffrin–Sabouroux 图 7 和 §4.5，赤道平面穿过底层球心。Chaumet–Belkebir 图 6 给定 27 个半径 7.95 mm 的球和中层中心 ((0,0,15.9)) mm。取 (3^3) 排列，三切面穿过中层中心。标称 $\varepsilon_r'=2.6$，总边长约 47.6 mm。球体并集为主参考，47.6 mm 包络盒是另列的形态敏感性指标，它允许判断外包络是否吻合。 |

来源：[Geffrin–Sabouroux 原始实验论文，图 5–7](https://iopscience.iop.org/article/10.1088/0266-5611/25/2/024001/pdf#page=9) · [Institut Fresnel 目录](https://www.fresnel.fr/3Ddatabase/parameters.php) · [Chaumet–Belkebir，图 1、6、8](https://www.fresnel.fr/perso/chaumet/articlepdf/Chaumet_IP_09.pdf)

脚本始终取 $\operatorname{Re}\chi\ge0.5$ 为预测支撑。体积和面积交并比计算预测支撑与标称几何内部实际相交的体积分数或面积分数。材料相对误差把反演的单元常数对比度与标称几何的单元平均对比度逐格对照，分别给出整域、纯材料区和纯背景。立方体体积分数用解析交叠，圆柱和球用每轴八个子格中点；同时给解析标称总体积及数值盒内体积。实物介电虚部没有逐体素标称参考，只保存拟合摘要。

图使用相同的介电实部色标 [1,4] 和相同的毫米坐标，白线勾出标称几何。切面位置由上表固定，候选按反演网格内的分片常数值取样，切面恰落在网格面时取正侧单元。几何对照固定，不从重建拟合位移或方向。每个支撑阈值和替代摆位均随报告保存。

每个物体另给当前网格可达到的盒内 IoU 上限。若任选 (k) 个预测支撑单元，占比最大的 (k) 个单元同时最大化交集、最小化并集。遍历 (k) 就能求出上限。160 mm 盒内，(24^3/32^3) 的上限分别为 TwoCubes 0.741/1.000，Cylinder 0.938/0.951，CubeSpheres 0.586/0.674。CubeSpheres 的逐球几何在这些网格上本身难以表达。

```bash
python fresnel_geometry_score.py --target target-01 --material /sealed/material.npz \
  --width-mm 160 --output /offline/twocubes.json --plot /offline/twocubes.png
```
