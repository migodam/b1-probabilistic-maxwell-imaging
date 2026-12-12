"""Detailed per-material tables and the same-geometry observation-grid diagnostic."""
from compare import *
from pathlib import Path
import sys,os
os.environ.setdefault('MPLCONFIGDIR',str(ART/'mpl'))
sys.path.insert(0,str(PREV))
import plots as draw
from plots import plt,Line2D, GREY, INK, clean
draw.OUT=HERE/'figures'
NAMES={'shell':'偏心核壳','hollow':'带孔空心立方体','gap':'双球'}
def title(c):
    name,v=c.split('_e')
    return NAMES[name]+' '+str(int(v))+(' †' if c in DEV else '')
def table():
    scores=retrieve()
    full=retrieve(budget='full')
    mesh=retrieve(32)
    m=[r for r in read(HERE/'matched.csv')] if (HERE/'matched.csv').exists() else []
    rows=['# 开域细网反演的逐件结果','','[正文](REPORT_ZH.md) · [24³ 主表](formal/scores24.csv) · [32³ 重评](formal/scores32.csv) · [累计时间](costs.csv) · [既有方法](../synthetic/TABLES_ZH.md)','',
     '四条新路径的物理场都在 22³ 计算。主表采用 180 s 截止时已完成原波复核的最佳 22³ 材料，历史对照沿用它们的 12³ 结果。全部九条件都曾曝光，† 为本轮开发两件。坐标、颜色和等值面在每图中固定。','',
     '连续、内部、背景 RMS 和 IoU 在共同 12³ 材料表达下评分。积分误差直接按各自原生材料与 24³ 真值的体积交叠积分。原生 IoU 也用未投影的实际表示。阈值一律为实对比度 0.30。图中上排数字为积分误差与原生 IoU，下排为扣空场 H1 和 H2。','',
     '时间是完整训练费用，包含未用于 180 s 选点的续算。四条新方法均独立承担全部共享初筛成本。补表另列完整路径的训练和两套参考结果。']
    for c in ALL:
        rows.extend(['','## '+title(c),'',
          '| 方法 | 连续 | 内部 | 背景 | IoU | 积分 | 原生 IoU | H1 | H2 | 秒 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for method in (*OLD,*M):
            q=scores[c,method]
            fd=('rel_l2','target_interior_rel_l2','background_rms','iou_30','native_fine_rel_l2','native_iou_30','h1_contrast_relative','h2_contrast_relative')
            rows.append('| '+method+' | '+' | '.join(f'{float(q[k]):.3f}' for k in fd)+f" | {float(q['paid_s']):.1f} |")
        rows.extend(['',f'![{title(c)} 的三向原生切面与等值面](figures/material_{c}.png)','',
          '### 网格敏感性及达到的阶段','',
          '前四项使用 180 秒内入选的同一估计。末四项使用把预设流程走完后的估计，仍按 24³ 参考。','',
          '| 方法 | 选中步骤 | 入选秒 | 32³ H1 | 32³ H2 | 全程连续 | 全程 IoU | 全程 H1 | 全程 H2 |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
        for method in M:
            a,b,z=scores[c,method],mesh[c,method],full[c,method]
            rows.append(f"| {method} | {a['stage']} {a['selected']} | {float(a['chosen_s']):.2f} | "+
                       ' | '.join(f'{float(b[k]):.3f}' for k in K[2:])+' | '+
                       ' | '.join(f'{float(z[k]):.3f}' for k in K)+' |')
        res=[r for r in m if r['target']==c]
        if res:
            rows.extend(['','### 同一 Mesh-Port 几何另做观测格读出','',
                 '保持全程入选参数不变，在已知观测网格重新计算，训练和选点均不变。两列均对该行对应的参考评分。','',
                 '| 参考格 | 留出 | 原 22³ 波 | 重新求解 | 新增秒 |','|---|---|---:|---:|---:|'])
            for q in res:
                rows.append(f"| {q['grid']}³ | {q['group'].upper()} | {float(q['reference_change']):.3f} | {float(q['resampled']):.3f} | {float(q['solve_s']):.2f} |")
    (HERE/'TABLES_ZH.md').write_text('\n'.join(rows)+'\n')

def matched_plot():
    rows=read(HERE/'matched.csv')
    kinds=[k for k in ('h1','h2') if any(r['group']==k for r in rows)]
    fig,axes=plt.subplots(len(kinds),2,figsize=(14.2,4.65*len(kinds)+1.4),squeeze=False)
    fig.subplots_adjust(left=.082,right=.975,top=.833 if len(kinds)>1 else .722,
                        bottom=.104 if len(kinds)>1 else .15,wspace=.16,hspace=.245)
    old,new='#813E66','#007C7B'
    labels={'shell':'Shell','hollow':'Hollow','gap':'Pair'}
    for i,kind in enumerate(kinds):
        y=np.arange(9)
        for j,n in enumerate(('24','32')):
            ax=axes[i,j]
            clean(ax)
            lookup={r['target']:r for r in rows if r['group']==kind and r['grid']==n}
            if not lookup:
                ax.set_axis_off()
                continue
            a=np.array([float(lookup[c]['reference_change']) for c in ALL])
            b=np.array([float(lookup[c]['resampled']) for c in ALL])
            end=max(1.09,max(a.max(),b.max())*1.10)
            for k in (2.5,5.5):ax.axhline(k,color='#CAD5DC',lw=1.)
            ax.axvline(1.,color='#547594',lw=.8,ls=':')
            ax.hlines(y,a,b,lw=2.6,color='#93A8B7')
            ax.scatter(a,y,marker='o',s=50,lw=1.6,edgecolors=old,facecolors='white',zorder=5)
            ax.scatter(b,y,marker='D',s=27,color=new,zorder=6)
            ax.set_ylim(8.57,-.57);ax.set_xlim(0,end)
            ax.set_yticks(y,[labels[c.split('_')[0]]+' '+str(int(c[-2:]))+(' †' if c in DEV else '') for c in ALL])
            ax.set_title(kind.upper()+'    /    '+n+'³ reference',loc='left',fontweight='bold',pad=7,fontsize=11.7)
            if i==len(kinds)-1:ax.set_xlabel('Relative scattering error')
    fig.text(.082,.952,'One recovered geometry, two observation grids',weight='bold',fontsize=17)
    fig.text(.973,.957,'MESH-PORT     /     FULL TRAJECTORY',weight='bold',fontsize=10.1,color=GREY,ha='right')
    fig.text(.082,.906 if len(kinds)>1 else .883,'Each row retains the same parameters and switches only the forward discretization. The dotted line marks the blank prediction.',
           fontsize=9.7,color=GREY)
    fig.text(.975,.906 if len(kinds)>1 else .883,'†   Development case',fontsize=9.7,ha='right',color=GREY)
    handles=[Line2D([0],[0],marker='o',mec=old,mfc='white',ls='',ms=7,mew=1.5),
             Line2D([0],[0],marker='D',color=new,ls='',ms=5)]
    fig.legend(handles,['Original 22³ prediction','Readout on the reference grid'],ncol=2,loc='upper center',
               frameon=False,bbox_to_anchor=(.53,.893 if len(kinds)>1 else .862),fontsize=10.1)
    draw.save(fig,'matched',True)
if __name__=='__main__':
    table()
    if (HERE/'matched.csv').exists():matched_plot()
