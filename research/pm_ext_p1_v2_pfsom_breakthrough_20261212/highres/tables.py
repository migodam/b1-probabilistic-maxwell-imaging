"""Render the score tables from the offline CSVs without touching reference inputs."""
import csv
from pathlib import Path

from common import HERE, BUDGETS, np
from seal import sealed

GROUP = {'N70':'常规 70 dB', 'N80':'常规 80 dB', 'HC06':'峰值 6', 'HC09':'峰值 9'}
BUDGET = {'short':'48 s', 'long':'300 s', 'full':'原停止', 'extended':'300 s 续算'}
METHOD = {'dbim':'DBIM', 'root':'Root-TRF', 'actroot':'Root-活动集'}
EVIDENCE = HERE/'evidence'


def records(name):
    with (EVIDENCE/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def val(z,digits=4,signed=False):
    if z is None or z=='' or not np.isfinite(float(z)):
        return '—'
    return f'{float(z):+.{digits}f}' if signed else f'{float(z):.{digits}f}'


def material_md():
    if sealed()['methods'] not in (['dbim','root'],['dbim','root','actroot']):
        raise ValueError('方法超出预定队列')
    summary=records('summary')
    paired=records('paired_summary')
    metrics=records('metrics')
    text=[]
    append=text.append

    def table(names,rows,labels):
        append('| '+' | '.join(names)+' |')
        append('|'+'---|'*labels+'---:|'*(len(names)-labels))
        for row in rows:
            append('| '+' | '.join(map(str,row))+' |')
        append('')

    def condition(r):
        return [GROUP[r['group']],BUDGET[r['budget']],METHOD[r['method']],r['eligible']+'/'+r['n']]

    def values(row,*keys):
        return [val(row.get(k)) for k in keys]

    append('# 四频三维逐层结果\n')
    append('主试验有六件常规几何各两种信噪比，另有三种强散射几何各两个峰值。汇总行对同一条件内各物体的读数逐列取中位数。相同物体跨信噪比、峰值、初值和预算都按配对解释。原停止同时保留按相对目标停止和达到评价上限两类结果。')
    append('\n[计分口径](README_ZH.md) · [全部端点](evidence/metrics.csv) · [配对差值](evidence/paired.csv) · [平均数与中位数](evidence/summary.csv) · [逐步轨迹](evidence/trajectory.csv)\n')
    labels=['材料条件','预算','方法','可用']
    append('## 一　材料与正交误差\n')
    append('全图和内部为相对 L2。背景为均方根，IoU 取 0.30 阈值。弱平方是弱非零方向的绝对平方和，弱比使用真材平方范数作分母。\n')
    table(labels+['全图','内部','背景','IoU','弱平方','弱比'],
          [condition(r)+values(r,'rel_l2','target_interior_rel_l2','background_rms','iou_30',
                               'x_weak_square','x_weak_over_truth') for r in summary],3)
    append('## 二　复波外推\n')
    append('H1 是两个未参与反演的无电流开路探头。H2 是 4.6 GHz 新频率的上三角。总波及差波以带噪测量为参考，净差波以无噪散射为参考，三者均为相对 L2。训练和留出的 σ 读数按原噪声折算。\n')
    table(labels+['训练 σ','H1 总波','H1 差波','H1 净差波','H1 σ','H2 总波','H2 差波','H2 净差波','H2 σ'],
          [condition(r)+values(r,'original_train_sigma',*(f'{g}_{item}' for g in ('h1','h2') for item in
                                ('raw_relative','contrast_relative','clean_contrast_relative','sigma')))
           for r in summary],3)
    append('## 三　同件变化与改善件数\n')
    append('每格列各 Root 臂减 DBIM 的同件差值中位数及改善件数。IoU 增大为好，其余指标降低为好。H1、H2 取无噪净差波。同胜要求全图、弱平方、H1 和 H2 同时严格下降。\n')
    variables=('rel_l2','target_interior_rel_l2','background_rms','iou_30','x_weak_square',
               'h1_clean_contrast_relative','h2_clean_contrast_relative')
    table(['材料条件','预算','方法','成对','全图','内部','背景','IoU','弱平方','H1','H2','同胜'],
          [[GROUP[r['group']],BUDGET[r['budget']],METHOD[r['method']],r['paired']]+
           [f"{val(r[k+'_median'],signed=True)} ({r[k+'_better']})" for k in variables]+
           [r['joint_clean_win']] for r in paired],3)
    append('## 四　计算代价与收敛\n')
    append('墙钟、CPU 和预测均以秒计。入池是首个可用四频材料的时刻。列中的实际耗时指本预算消耗的在线墙钟，完整总时计至整条轨迹结束。训练采集另计 48 s。收敛按各优化器的正停止码计数。\n')
    table(labels+['已收敛','入池','选点墙钟','选点 CPU','实际耗时','重解','完整总时','完整 CPU'],
          [condition(r)+[r['converged_by_budget']]+[val(r.get(k),2) for k in
             ('first_seconds','seconds','cpu_seconds','realized_wall','prediction_seconds','wall_total','cpu_total')]
           for r in summary],3)
    append('## 五　完整停止的逐件结果\n')
    append('本表包含额外两档壳体起点，按实际初值排列。弱平方为绝对能量。H1、H2 为净差波。末列为完整优化器的实际停止原因。\n')
    table(['对象','dB','初值','方法','全图','弱平方','H1','H2','耗时','停止'],
          [[r['target'],r['snr_db'],r['initial'],METHOD[r['method']]]+
           values(r,'rel_l2','x_weak_square','h1_clean_contrast_relative','h2_clean_contrast_relative')+
           [val(r['wall_total'],2),r['full_stop']] for r in metrics if r['budget']=='full'],4)
    if 'actroot' in sealed()['methods']:
        append('## 六　固定轮廓，改变二次步求解器\n')
        append('下表单列 Root-活动集 减 Root-TRF 的配对中位差。负值对应误差下降。该对照同时改变步长全局化和局部二次近似，不能只归因于活动集的界处理。\n')
        labels=('rel_l2','x_weak_square','h1_clean_contrast_relative','h2_clean_contrast_relative','wall_total')
        table(['材料条件','预算','成对','全图','弱平方','H1','H2','完整总时差','同胜'],
              [[GROUP[r['group']],BUDGET[r['budget']],r['paired']]+
               [val(r[k+'_median'],signed=True) for k in labels]+[r['joint_clean_win']]
               for r in records('solver_summary')],2)
    append('## 七　高对比逐件停止情况\n')
    append('墙钟截断时只取截止前已接受的四频材料。若尚无可用材料，标记未入池。相对目标、相对步长与投影梯度为正停止码。评价触顶、线搜索失败和阻尼触顶均保留为未收敛。试算次数含低频延拓。\n')
    lookup={(r['case'],r['method'],r['budget']):r for r in metrics}
    stop_labels={'relative_objective':'相对目标','relative_step':'相对步长',
                 'projected_gradient':'投影梯度','wall_limit':'墙钟截断',
                 'evaluation_limit':'评价触顶','armijo_line_search_failed':'线搜索失败',
                 'non_descent_quadratic_step':'非下降步','damping_limit':'阻尼触顶'}
    def endpoint(row):
        if row['eligible']!='True':
            return '未入池'
        return stop_labels.get(row['stop'],row['stop'])
    items=[]
    for r in metrics:
        if r['budget']!='full' or not r['group'].startswith('HC'):
            continue
        early=lookup[r['case'],r['method'],'short']
        middle=lookup[r['case'],r['method'],'long']
        items.append([r['target'],r['initial'],METHOD[r['method']],endpoint(early),val(early.get('seconds'),2),
                      endpoint(middle),endpoint(r),r['total_trials'],val(r['wall_total'],2)])
    table(['材料','初值','方法','48 s 状态','48 s 选点时刻','300 s 状态','完整停止','试算数','完整用时'],items,4)
    append('## 八　独立的 300 s 延续试验\n')
    append('此表保留原先各臂的实付时间与四频基准点。在 300 s 内按正停止码结束的解保持不变。未正停且尚有余额的主条件继续求原物理目标，按原实付时间加延续的总时钟截断。该结果单列，不替换原预算比较。\n')
    supplemental=records('wall_metrics')
    labels=['材料条件','预算','方法','可用','延续数','收敛数','全图','内部','背景','IoU','弱平方','弱比','H1 净差波','H2 净差波']
    items=[]
    for r in records('wall_summary'):
        continued=sum(a['extended']=='True' and (a['group'],a['method'])==(r['group'],r['method']) for a in supplemental)
        items.append(condition(r)+[continued,r['converged_by_budget']]+
                     values(r,'rel_l2','target_interior_rel_l2','background_rms','iou_30','x_weak_square',
                            'x_weak_over_truth','h1_clean_contrast_relative','h2_clean_contrast_relative'))
    table(labels,items,3)
    append('下表只列实际续算的轨迹。时钟均为秒。返回时间含已经发出而在时限后返回的试算，逾时材料不能入选。各差值均为本次选中点减本臂在原次数上限处的读数。目标下降并不保证材料误差或外推同时改善。\n')
    items=[]
    for r in supplemental:
        if r['extended']!='True':
            continue
        items.append([r['target'],r['snr_db'],METHOD[r['method']],endpoint(r),
                      *[val(r[k],2) for k in ('original_s','added_s','wall_total','seconds')],
                      r['extension_selected'],*[val(r[k+'_change_from_cap'],5,signed=True) for k in
                       ('objective','rel_l2','x_weak_square','h1_clean_contrast_relative','h2_clean_contrast_relative')]])
    table(['对象','dB','方法','状态','原用时','增量','返回','选点','新增点序号','Δ目标','Δ全图','Δ弱平方','ΔH1','ΔH2'],items,4)
    append('## 九　实材料正交分量与罚项放宽幅度\n')
    append('可检、弱和零均为各子空间绝对平方和的中位数。后三列分量以同一投影真材的平方范数归一化。逐件分量满足加法，分别取中位数后不再有加法关系。罚项放宽指在各自端点上相对母二次罚减少的百分数。各臂位置不同，不能把两个罚量直接相减。\n')
    items=[]
    for r in summary+records('wall_summary'):
        if r['budget']=='long':
            continue
        items.append(condition(r)+[val(r['x_'+k+'_square'],2) for k in ('detectable','weak','numerical_null')]+
                     [val(r['x_'+k+'_over_truth']) for k in ('detectable','weak','numerical_null')]+
                     [val(0. if r['method']=='dbim' else 100.*float(r['prior_reduction']),1)])
    table(['材料条件','预算','方法','可用','可检','弱','零','可检比','弱比','零比','罚项放宽 %'],items,3)
    append('主条件的 300 s 选点与原停止相同。逐件绝对量、占本次误差比和归一化量见[原端点](evidence/metrics.csv)及[续算端点](evidence/wall_metrics.csv)。各条件的奇异值分区见[秩表](evidence/ranks.csv)。\n')
    (HERE/'TABLES_ZH.md').write_text('\n'.join(text))


if __name__=='__main__':
    material_md()
