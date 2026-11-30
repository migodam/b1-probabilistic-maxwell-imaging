# 阶段 2 独立审查：短预算损失与两级网络的实际增益

**84 个既有观测上，冻结级联未延续长预算纯物理的通过结果。** R13/R14 的短物理和守门交付都是 16/72 件高质量，长物理为 26/72。三个 Fresnel 实物的六条观测全部回退，未见源误差中位从长物理的 0.27763 变为短物理的 0.89002。两次网络提案、两次无损物理校正和公开守门的中间图均已留存，因而可以把预算损失与学习提案带来的改变分别计数。此处按 72 件材料、一件 Austria 几何、三件 Fresnel 实物计独立单位。[504 行冻结输出](results/tap_frozen_stage1_existing.csv) · [84 行长预算纯物理](results/repair06_stage1.csv) · [阶段 2 判读预案](ASTRA_GATE1_REVIEW_ZH.md)

## 1　72 件材料的逐步归因

表中误差与 IoU 取 72 件的中位数，均值另列以便相加。高质量要求全图 L2≤0.5 且 IoU≥0.7，失控为全图 L2>1.5。最后一行是从同一输入独立运行的长物理，前六行沿冻结的 60+12+12 步链条产生。

|实际交付或中间图|全图 L2 中位|全图 L2 均值|内部 L2 中位|背景 L2 中位|IoU 中位|高质量|失控|
|---|---:|---:|---:|---:|---:|---:|---:|
|60 步短物理|0.50021|0.65043|0.4164|0.1793|0.5125|16|0|
|第一残差网|0.94434|0.97056|0.7690|0.3297|0.3726|0|4|
|中段 12 步无损校正|0.87618|0.87935|0.7161|0.3773|0.4260|2|1|
|第二残差网，即末次抛光前的原图|0.90219|0.89846|0.7715|0.3421|0.4155|0|1|
|末段 12 步后的未守门候选|0.86997|0.85090|0.7438|0.3573|0.4130|2|0|
|守门交付|0.50021|0.63138|0.4164|0.1861|0.5304|16|0|
|300 步长物理 DR|0.39616|0.55261|0.3507|0.1295|0.6320|26|0|

- 第一网使全图 L2 平均增加 0.32013，25 件改善、47 件恶化。中段物理平均挽回 0.09121，52 改善、9 恶化、11 平。
- 第二网使全图 L2 平均增加 0.01911，13 改善、59 恶化。末端物理平均挽回 0.04756，43 改善、10 恶化、19 平。未守门的最终候选相对短物理仍为 28 胜 44 负，平均误差增加 0.20047。
- 守门接受 20 件、拒绝 52 件。20 件获选的全图与内部 L2、IoU 均比各自短物理改善，19 件背景 L2 恶化。获选组的全图 L2 中位从 0.99214 降到 0.92631，IoU 中位从 0 升到 0.32513。拒绝组短物理 L2 中位为 0.42836，其中 8 个候选原可改善全图 L2，7 个原可改善内部 L2。末段物理形成的两件高质量候选均被拒绝，最终 16 件高质量全部由回退交付，与短物理的 16 件逐件相同。
- 以同一分母计算，60 步缩短造成相对长物理的平均全图 L2 差额 0.09783。守门级联收回 0.01905，即 19.5%，余差 0.07878。长物理另有 10 件达到高质量。比较最终材料，R13 高质量为 11 对长物理 18，R14 为 5 对 8。R13/R14 的级联相对长物理全图 L2 共 17 胜、55 负。[逐件选点和材料分区评分](results/tap_frozen_stage1_existing.csv) · [配对诊断与选择身份复核](results/network_diagnostics.json)

逐步差给出冻结链条在该位置实际造成的材料变化。最终 CSV 为 84 条级联记录保存了短物理及交付的公开目标，但缺少每个中间图各自的公开目标序列，不能凭这些材料分数补写第一网、第二网各自的 Φ 变化。相同工作量的恒等网络干预在下文独立材料上实做。

## 2　实际端口、预算与对照公平性

|Fresnel 2005 有向未见源|短物理|第一网|中段物理|第二网原图|末段未守门|守门交付|长物理|
|---|---:|---:|---:|---:|---:|---:|---:|
|Twin 8 GHz，13 发|0.9077|1.1403|1.1500|1.0600|1.0691|0.9077|0.2559|
|Twin 8 GHz，6 发|0.8723|1.0549|1.0554|1.0729|1.0739|0.8723|0.2993|
|Int 6 GHz，6 发|0.3143|1.2960|1.3179|1.2936|1.2647|0.3143|0.1325|
|Int 8 GHz，6 发|1.0768|1.5135|1.4539|1.3776|1.3223|1.0768|0.9921|
|Ext 6 GHz，6 发|0.5744|1.1644|1.0793|1.0544|1.0080|0.5744|0.2225|
|Ext 8 GHz，6 发|1.4021|1.4734|1.4804|1.5402|1.5581|1.4021|0.4313|
|六观测中位|0.89002|1.23019|1.23398|1.18327|1.16930|0.89002|0.27763|
|去互易重叠后的中位|0.89309|1.22353|1.23324|1.17825|1.16649|0.89309|0.27779|

第一网在六个观测上均恶化，末校正后六个候选仍然全部逊于短物理。守门没有采用它们，故交付相对长物理的误差增加，逐件全部来自退回 60 步短骨架。六项中位墙钟为短物理 4.54 秒、完整级联 13.34 秒、长物理 6.08 秒。逐观测比较，长物理在全部六项上既更快也更准。Austria 同样 0/6 接受，60 步图的六个原门槛均未达到，全图 L2 中位为 0.84055，长物理为 0.53711。另有两个 Austria 候选虽可改善各自短物理的全图 L2，公开守门仍将它们拒绝。R13/R14 则有实际时间优势，完整级联墙钟中位 2.456 秒，长物理为 5.374 秒。上述数字是原定合同的实记时间，网格、路由和原物理审计成本随组别变化。[短、长物理与 504 行实记费用](results/tap_frozen_stage1_existing.csv) · [长预算独立复跑](results/repair06_stage1.csv)

三个学习臂各含 237,826 个参数，训练 1,536 件、选择权重 192 件。第一网和第二网各自的验证损失最低点在第 24 和第 6 遍，分别为 0.24414 和 0.24434。BP 和 Soft 对照的主评分采用未经守门的原图，完整级联的主评分采用经守门的交付图。三者应按同种输出并列。[冻结权重和完整优化记录](weights/WEIGHTS_FROZEN.json) · [阶段 2 物理、权重与选择合同](STAGE2_FROZEN_ZH.md)

|相同输出定义|BP 加 U-Net|Soft 加后处理 U-Net|完整级联|
|---|---:|---:|---:|
|72 件原图全图 L2 中位|0.8321|0.8520|0.9022|
|72 件原图高质量 / 失控|0 / 2|0 / 0|0 / 1|
|72 件守门后全图 L2 中位|0.9134|0.8406|0.5002|
|72 件守门后高质量 / 失控|0 / 0|4 / 0|16 / 0|
|实物原图未见源中位|1.2642|1.0740|1.1833|
|实物守门后未见源中位|0.9924|0.9262|0.8900|

完整级联的“原图”已经支付一次中段校正，末校正后的完整级联未守门材料中位为 0.86997、实物为 1.16930。各臂守门比较的短物理初值不同。完整级联在守门列上的优势混合了短物理骨架、提案及回退，实物六项都来自短物理本身。[各方法原图、守门与纯物理字段](results/tap_frozen_stage1_existing.csv)

## 3　一次独立最小修复及其否证

第一网每像素的原始增量是 $10\tanh z$，另由材料盒裁剪。其输入包括材料、归一化梯度和总场幅值，归一化抹去了显式梯度范数。因而网络可对质量已好的初值给出较大的绝对改变量。这是一个可检验的步长假设，场和材料自身仍可能间接携带当前误差信息。[网络输出与物理特征的实现](cascade_unet.py)

只缩放第一网经过裁盒的材料增量，固定原网络权重、第二网、两次 12 步物理和求解资格。设第 $i$ 件的短物理为 $b_i$，第一网输出为 $m_{1i}$，$d_i=m_{1i}-b_i$，真材料为 $t_i$。在独立开发材料上等权最小化相对均方误差。定义

$$
A=\sum_i\frac{\langle d_i,t_i-b_i\rangle}{\|t_i\|^2},\qquad
D=\sum_i\frac{\|d_i\|^2}{\|t_i\|^2},\qquad
\hat\lambda=\operatorname{clip}_{[0,1]}(A/D).
$$

相对基线的总平方误差变化恰为 $D\lambda^2-2A\lambda$。若 $A\le0$，所有正步长在这组数据上都无益。若 $0<A<D/2$，能量上的最优步长正且小于 0.5，原单位步过大。推理对每件一律用 $b_i+\hat\lambda d_i$，凸组合保持实材料盒，无按样本回退。

**在读取新验证数据前固定设计与判据。** 沿用冻结生成器的 validation 随机角色，开发编号 4096–4103，验证 4120–4127。两组各覆盖八个形状家族、独立材料和噪声种子。16 个 32² 支撑彼此不同，且与原 1,536+192 个训练和选权重材料的登记支撑均无重合。本地 CPU 按正式 96²→32²、6–12 个公开入射及其原接收掩码运行，额外在第 0–1、第 1–2 个公开源角的中点各放一条新入射。两个新入射只用于离线复核，参考为 96² 原物理的无噪复数场，全接收方向纳入误差。16 次细网格前向最大逐源残差为 $3.61\times10^{-11}$，八件验证的三条候选分支共 24 次未见源评估，最大粗网格逐源残差为 $8.43\times10^{-9}$。

对照在相同 60+12+12 步位置将两网均替换成恒等映射，仍做两次物理校正。比较该对照、原单位步级联、只缩第一网三种未守门候选。事前要求缩步方案的八件平均全图 L2 同时优于两个对照，并且其内部 L2 和未见复场均值不劣于恒等物理对照。八件开发材料一次给出 $A=4.90653,D=33.14123,\hat\lambda=0.1480491$。其中材料 4102 的短物理误差 0.3665、原第一网误差 5.2013，贡献了 $D$ 的 81.66%。该材料保留在其既定分母中。

|独立验证八件的算术均值|两处恒等、相同物理日程|原冻结级联|只缩第一网，λ=0.1480491|
|---|---:|---:|---:|
|全图 L2|0.81747|**0.68727**|0.72260|
|内部 L2|0.79819|**0.52024**|0.69988|
|IoU|0.14474|**0.60851**|0.15518|
|两条未见源复场误差|0.75056|0.80776|**0.70003**|
|高质量 / 失控件数|0 / 0|2 / 0|0 / 0|

|新验证材料|恒等全图 L2|原网络全图 L2|缩步全图 L2|恒等未见源|原网络未见源|缩步未见源|
|---|---:|---:|---:|---:|---:|---:|
|4120|0.8507|1.1239|0.6624|0.9945|1.0158|0.9278|
|4121|0.9534|0.5579|0.8732|0.8441|0.8009|0.8644|
|4122|0.9059|0.4879|0.7876|0.8890|0.9076|0.9942|
|4123|0.8880|1.0395|0.7815|0.9896|0.8155|0.7485|
|4124|0.9831|0.4870|0.8947|1.0614|0.8156|0.5711|
|4125|0.9346|0.8081|0.7736|1.0014|1.0707|1.1447|
|4126|0.6406|0.6573|0.6346|0.1266|0.8600|0.2501|
|4127|0.3833|0.3367|0.3730|0.0978|0.1761|0.0993|

**缩步修复未通过联合判据。** 缩步相对恒等物理的全图与内部 L2 均为 8/8 改善，但全图相对原网络只有 4/8 改善且均值更差。未见源相对恒等物理仅 3/8 改善，较低均值集中在少数降幅大的对象。原网络在这类新生成材料上取得明显的内部和结构收益，实物端口或所有阵列仍不能外推。单一标量可减少极端样本的过冲，眼下没有同时修复材料与端口的独立证据。开发与验证分母固定，此试验不与其他开发队列合并，也不改本轮冻结权重。

## 4　投稿主张的范围

本轮能写实的神经部分有两项。其一，冻结级联在一个与训练生成方式相同、材料种子独立的八件小样本上，即使完全关闭守门，也能改善平均内部 L2 和 IoU，同时使两条未见源的平均预测变差。其二，在已登记的 72 件历史材料上，公开原 Maxwell 目标选出 20 个低质量短物理初值上的有效候选，选中组全图和内部 L2 均改善，19 件背景误差恶化，其余 52 件交由原物理回退。后者应以筛选后的子组和全 72 件的净效果共同报道。

跨网格修复、阵列无关定量恢复、Fresnel 零微调优越性和短网络替代长物理均缺乏这批数据的支持。最有辨识力的正文主图应同时呈现原图、物理抛光、守门图及长物理，并用同一色标展示强、弱短物理初值各自怎样变化。阶段 1 的纯物理通过与阶段 2 的网络结果各有自己的证据。[阶段 1 物理贡献审查](ASTRA_GATE1_REVIEW_ZH.md) · [已冻结网络配对诊断](results/network_diagnostics.json)

## 附录　本地独立小试复现

在本轮目录执行以下命令会从本文直接提取实跑入口并逐件输出计数、分数与原 Maxwell 残差。输入为原生成器、已有训练与验证支撑登记和已冻结权重，只在内存中生成本附录的 16 件新材料。此次 CPU 算例计时 16.29 秒。所有对照共用每个材料的 60 步起点，外层脚本计时含全部新观测、推理和离线新入射评价，不能用于比较分支间速度。

```sh
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 ../../Gaussian/.venv_nn/bin/python -B - <<'PY'
from pathlib import Path
text = Path("ASTRA_STAGE2_REVIEW_ZH.md").read_text()
source = text.split("<!-- astra-stage2-run" + " -->\n```python\n", 1)[1].split("\n```", 1)[0]
exec(compile(source, "astra-stage2-reproduction", "exec"))
PY
```

<details><summary>八件开发与八件验证的完整可执行入口</summary>

<!-- astra-stage2-run -->
```python
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import json
import math
import time
import numpy as np
import torch
from campaign_inputs import _make_case
from cascade_unet import CascadeResidualNet,neural_context,neural_physics,physical_features,material_proposal,_raw_audit
from cpu_reference import score_material
from synthetic_forward import ROOT_ENTROPY,ROLES,declared_conditions,make_acquisition,make_material,geometry_digest,fine_prediction

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.manual_seed(20261130)
net=CascadeResidualNet().eval()
net.load_state_dict(torch.load('weights/avl_cie_net.pt',map_location='cpu',weights_only=True))
known=set()
for role in ('train','validation'):
    with open('results/tap_'+role+'/manifest.json') as f:
        known.update(g['support32_blake2b'] for g in json.load(f)['materials'].values())
new_supports=set()

def extra_waves(public,n,rot):
    _,_,_,centers,_,k=public
    theta=rot+np.pi*np.array([1,3])/n
    return np.exp(1j*k*centers@np.array([np.cos(theta),np.sin(theta)]))

def develop_case(index):
    role='validation'
    e,geom,noise,n,nr,fine,(side,)=declared_conditions(role,index)[0]
    rng=np.random.default_rng(np.random.SeedSequence([ROOT_ENTROPY,ROLES[role],index,0,32]))
    rotate=rng.uniform(-np.pi/3,np.pi/3)
    eps=rng.standard_normal((nr,n))+1j*rng.standard_normal((nr,n))
    fp=make_acquisition(fine,e,geom,rng,tx=n,rx=nr,rotate=rotate)
    B,S,mask,p,rad,k=fp
    both=(np.column_stack((B,extra_waves(fp,n,rotate))),S,np.column_stack((mask,np.ones((nr,2),bool))),p,rad,k)
    fine_m,_,_=make_material(role,index,fine)
    y_comb,receipt=fine_prediction(fine_m,both,'cpu')
    clean=y_comb[:,:n]
    hidden=y_comb[:,n:]
    eps=np.where(mask,eps,0)
    delta=noise*np.linalg.norm(clean)
    y=clean+eps*delta/np.linalg.norm(eps)
    coarse=make_acquisition(side,e,geom,rng,tx=n,rx=nr,rotate=rotate)
    B,S,_,grid,rad,k=coarse
    held=(extra_waves(coarse,n,rotate),S,np.ones((nr,2),bool),grid,rad,k)
    truth,support,_=make_material(role,index,side)
    dg=geometry_digest(support.reshape(side,side))
    if dg in known or dg in new_supports:
        raise ValueError('Fresh support collision')
    new_supports.add(dg)
    tag=f'astra_gain_{index}'
    case=_make_case(tag,tag,role,role,B,S,y,grid,(side,side),rad,k,mask=mask,delta=delta,initial=np.zeros(len(grid)))
    res=receipt['solves'][0]['max_original_state_relres']
    return case,truth,held,hidden,res

def values(m,truth):
    return score_material(m.detach().numpy(),truth)

def polish(ctx,m):
    return ctx.run('soft_cie',initial=m,steps=(12,),polish=True)['material']

def final_candidate(ctx,base,full1,alpha):
    no_net=alpha is None
    first=base if no_net else base+alpha*(full1-base)
    middle=polish(ctx,first)
    f=physical_features(ctx,middle,direct_adjoint=True)
    raw=middle if no_net else material_proposal(net.second,f,ctx)
    r=_raw_audit(ctx,raw)
    if not r['qualified']:
        raise RuntimeError('Unqualified raw reference')
    return polish(ctx,raw)

def hidden_error(m,held,hidden):
    pred,receipt=fine_prediction(m.detach().numpy(),held,'cpu')
    return np.linalg.norm(pred-hidden)/np.linalg.norm(hidden),receipt['solves'][0]['max_original_state_relres']

def show(record):
    print(json.dumps(record,ensure_ascii=True),flush=True)

begin=time.perf_counter()
cal=[]
check=[]
with torch.no_grad():
    for i in list(range(4096,4104))+list(range(4120,4128)):
        case,truth,held,hidden,fine_err=develop_case(i)
        ctx,route=neural_context(case,'avl_cie_net','avl_repaired','cpu',torch.complex64,10.)
        result=neural_physics(ctx,'avl_cie_net',route)
        B=result['material']
        first=material_proposal(net.first,physical_features(ctx,B),ctx)
        d=(first-B).numpy().astype(np.float64)
        bn=B.numpy().astype(np.float64)
        denom=np.dot(truth,truth)
        p=float(np.dot(d,truth-bn)/denom)
        q=float(np.dot(d,d)/denom)
        if i<4120:
            cal.append((p,q))
            show(dict(cal=i,num=p,den=q,first=values(first,truth)['rel_l2'],base=values(B,truth)['rel_l2'],max_fine=fine_err))
            if i==4103:
                gain=float(np.clip(sum(x for x,y in cal)/sum(y for x,y in cal),0.,1.))
                show(dict(gain=gain,num=sum(x for x,y in cal),den=sum(y for x,y in cal)))
        else:
            arms={}
            max_held=0.
            for name,a in [('identity',None),('unit',1.),('frozen_gain',gain)]:
                m=final_candidate(ctx,B,first,a)
                score=values(m,truth)
                hs,rr=hidden_error(m,held,hidden)
                max_held=max(max_held,rr)
                arms[name]={k:score[k] for k in ('rel_l2','int_l2','iou')}
                arms[name]['hidden']=float(hs)
            out=dict(check=i,num=p,den=q,first=values(first,truth)['rel_l2'],base=values(B,truth)['rel_l2'],scaled_first=values(B+gain*(first-B),truth)['rel_l2'],arms=arms,max_fine=fine_err,max_held=max_held)
            check.append(out)
            show(out)
show(dict(seconds=time.perf_counter()-begin,materials=len(new_supports),known_supports=len(known)))
```

</details>


