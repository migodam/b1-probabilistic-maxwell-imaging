"""Render paired grid readouts and the separate CPU repeatability audit."""
from figures import *
import json
from statistics import median
def run():
    data=read(EVIDENCE/'fine_diagnostic.csv')
    assert len(data)==36
    traces=read(EVIDENCE/'cloud_closure.csv')
    cpu=json.loads((EVIDENCE/'cloud_cpu.json').read_text())
    clocks=json.loads((EVIDENCE/'fine_readout.json').read_text())
    assert len(traces)==12
    total={k:sum(int(r[k+'_unequal']) for r in traces) for k in ('inp','layers','h1','h2')}
    text=['# 换网格与换前端分别会改变什么','',
          '[主报告](REPORT_ZH.md) · [预先固定的分包](accelerator/FREEZE_ZH.md) · [Colab 复算](HANDOFF_ZH.md) · [逐件复波](evidence/fine_diagnostic.csv)','',
          '## GPU 重算固定材料的 24³ 正演','',
          '每件材料在 12³ 上反演。锁住第六步结果，把每个体元复制到八个细格。频率、名义负载和接收定义不变，改用与生成侧同级别的 24³ Galerkin 正演。相比原读出，这里同时改变了离散与数值实现。新运算没有增加材料自由度、反推真实开关或修正材料。H1 和 H2 仍对同一份带噪留出测量，用复热噪声 RMS 作单位。','',
          '|dB|臂|H1 原|H1 细|ΔH1|H2 原|H2 细|ΔH2|双降|新双通过|',
          '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in ['70','80']:
        for arm in ['C','A','B']:
            g=[r for r in data if r['snr']==s and r['arm']==arm]
            def med(k):return median(float(r[k]) for r in g)
            n=sum(float(r['h1_delta'])<0 and float(r['h2_delta'])<0 for r in g)
            v=sum(int(r['h1_pass_24'])*int(r['h2_pass_24']) for r in g)
            text.append(f"|{s}|{arm}|{med('h1_12'):.2f}|{med('h1_24'):.2f}|{med('h1_delta'):+.2f}|{med('h2_12'):.2f}|{med('h2_24'):.2f}|{med('h2_delta'):+.2f}|{n}/6|{v}/6|")
    text+=['','Δ 是逐件细减粗后取中位数，原列与细列为六件各自中位数。相同的六件在两个 SNR 下重复，三种方法也在同一物体上计算。图中改用相对变化，零线左侧为误差下降。一个点代表同一材料预测的两次读出。','',
           '![两种正演的逐件复波变化](figures/mesh.png)','',
           '### 云端计算费时','',
           '每包 18 份材料，包含四频 H1 和单频 H2，共 90 个多右端场解。每个场解审计 16 个发射模式和两个开路探头模式。GPU 用复单精度 FFT，云端 CPU 以复双精度在同一离散核上复查原方程。GPU 计时从开始读材料起，含建模、场解、传输到 CPU、验算和端口读出。分配机器、传入分包、最后序列化和下载另计。峰值指 PyTorch 跟踪的已分配显存。','',
           '|dB|GPU|计算 s|其中 CPU 复验 s|体域卷积右端|CPU 回退右端|最大相对残差|显存 MiB|',
           '|---:|---|---:|---:|---:|---:|---:|---:|']
    for m in clocks:
        def qty(k):return sum(q.get(k,0) for q in m['ledgers'])
        assert qty('mps_cpu_c128_audit_rhs')>=1620
        text+=[f"|{m['snr']}|{m['gpu']}|{m['s']:.2f}|{qty('mps_cpu_c128_audit_wall_s'):.2f}|{qty('cuda_rhs')}|{qty('cpu_fallback_rhs')}|{max(t['error'] for t in m['audit']):.3g}|{m['cuda_peak_bytes']/2**20:.1f}|"]
    text+=['','[逐频求解、GPU 和云端 CPU 账本](evidence/fine_readout.json)内沿用父代码的 mps_cpu_c128_audit 字段名，表示公用的 CPU 双精度审计。求解设备以每包 gpu 字段为准。两个任务均为额外压力测试，不累加进原 12³ 推理计时。','',
          '## 同一个量化步距下，校准能否逐层复现','',
          '同一云端 CPU 上，用两条独立计算分别执行理想参考面与弯缆去嵌路径。两面同时使用 2⁻²⁸ 单位的实部与虚部量化，间距沿用独立诊断件 032 的数值检验。网络参数和六步物理轨迹固定。只比较两条路径之间的数组，整个云端包都没有 H1/H2 测量或目标材料。','',
          '|比较量|共比较的元素|数值不等的元素|最大相对差|','|---|---:|---:|---:|']
    for k,lab,count in [('inp','复输入上三角',12*960),('layers','六层材料',12*6*1728),('h1','H1 复预测',12*768),('h2','H2 完整 4×4 复预测',12*24*16)]:
        text+=[f"|{lab}|{count:,}|{total[k]}|{max(float(r[k+'_rel']) for r in traces):.3g}|"]
    jobs=cpu['jobs']
    text+=['',f"两档共 12 对，实际运行 {len(jobs)} 次六步展开与独立复波读出。两进程批次墙钟 {cpu['wall_s']:.2f} s，作业进程 CPU 合计 {sum(r['cpu_s'] for r in jobs):.2f} s。原方程最大相对残差 {max(r['max_state'] for r in jobs):.3g}。H2 此处检查预测矩阵的所有元素，正式评分只用互易上三角。不同主机、跨量化边界、独立加噪或标定之后再发生漂移时，不保证相等。该控制只检验数值闭合，没有对它计算盲测胜负或挑选权重。",
          '', '[逐物体差值](evidence/cloud_closure.csv) · [云端 CPU 工时](evidence/cloud_cpu.json) · [复算脚本](accelerator/canonical.py)']
    (HERE/'CLOUD_ZH.md').write_text('\n'.join(text)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(11.2,7.8),sharex=False)
    fig.subplots_adjust(top=.775,bottom=.1,left=.18,right=.97,wspace=.27,hspace=.38)
    heading(fig,'06   /   FIXED MATERIAL','Does a finer forward grid close the wave error?',
            'Change in residual (%)   /   Same material on both grids   /   Left of zero is better   /   No refitting')
    for i,s in enumerate(['70','80']):
        for j,k in enumerate(['h1','h2']):
            ax=axes[i,j]
            ax.axvline(0,lw=1.15,color=INK)
            for t,(arm,marker) in enumerate([('C','o'),('A','D'),('B','^')]):
                def change(n):
                    r,=[r for r in data if r['target']==n and r['snr']==s and r['arm']==arm]
                    return 100*float(r[k+'_delta'])/float(r[k+'_12'])
                xs=[change(n) for n in TARGETS]
                y=np.arange(6)+(t-1)*.23
                ax.hlines(y,0,xs,colors=COL[arm],lw=1.1,alpha=.56)
                ax.scatter(xs,y,color=COL[arm],s=26,label=arm,marker=marker,zorder=4)
            ax.set_title(['Hidden receivers','4.6 GHz'][j]+'   /   '+s+' dB',loc='left',fontsize=11,pad=7)
            ax.set_yticks(range(6),LABELS if not j else ['']*6,fontsize=9.5)
            ax.set_ylim(5.6,-.6);ax.grid(axis='x',color=LINE,lw=.65)
            ax.tick_params(axis='x',labelsize=9)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}%'))
            ax.margins(x=.09)
    axes[0,0].legend(ncol=3,bbox_to_anchor=(2.3,1.6),loc='upper right',frameon=False)
    fig.text(.18,.022,'C   Physics only       A   Learned material update       B   Training-free denoiser',fontsize=9.5,color=MUTED)
    save(fig,'mesh',245)
if __name__=='__main__':run()
