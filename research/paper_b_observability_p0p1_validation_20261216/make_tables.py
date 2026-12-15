"""Numerical appendix generated directly from the scored table."""
from plots import *
def f(x):return f'{float(x):.4f}'
def interval(q,x):return f(q[x])+' ['+f(q[x+'_lo'])+', '+f(q[x+'_hi'])+']'
def make():
    s=['# 数值附录　十件新材料和十台模拟装配','[主报告](REPORT_ZH.md) · [全部切片与复波](explore.html) · [预测表](data/results.csv) · [逐件区间](data/per_target.csv) · [成对比较](data/pairs.csv)',
       '数值均为比值。每件先取装配中位数，表末再取十件中位数。标称每件一台。投影是 8³ 自由体素在 16³ 真值下的精确相对 L² 下限。无源 Virtual VNA 和 S1 共享带噪输入。双波列为 H、O 相对误差都不超过 0.10 的次数。时间为单次估计经过秒的中位数，触发时计入前一次。']
    def tab(header,q):
        s.append('\n'.join(['|'+'|'.join(header)+'|','|---|'+'---:|'*(len(header)-1)]+['|'+'|'.join(map(str,r))+'|' for r in q]))
    how={'zero':'零初值','switched':'残差切换','sphere':'球','continuation':'逐频','restart':'四段重启','VPD':'阻尼'}
    for cond,env in [('nominal','标称'),('offset','全交叉偏差')]:
        for rule in ('zero','switched'):
            s.append('## '+env+' · '+how[rule])
            q=[]
            for j in range(1,11):
                q.append([j,f(one('targets',target=j)['floor'])]+[f(one('per_target',target=j,layout=n,condition=cond,strategy=rule)['rel']) for n in ARMS])
            q+=[['中位',f(np.median([float(t['floor'])for t in rows('targets')]))]+[f(one('summary',layout=n,condition=cond,strategy=rule)['rel'])for n in ARMS]]
            tab(['材料','投影',*ARMS],q)
            q=[]
            for n in ARMS:
                a=one('summary',layout=n,condition=cond,strategy=rule)
                q.append([n,interval(a,'rel')]+[f(a[k]) for k in ('IoU','inside','bg_rms','H','O','rms','total_sec')]+[a['dual_wave']+'/'+a['count'],a['capped']])
            tab(['布局','相对 L² [95%]','IoU','内部','背景 RMS','H','O','原波 RMS','秒','双波','达上限'],q)
        s.append('### '+env+'的逐件配对')
        s.append('A 减 B 逐件差的中位数。负数对 A 有利。胜平负按十个材料计算，全部配对列保留每次装配结果。区间以材料和装配为重抽单位。')
        q=[]
        for a in subset('pairs',condition=cond,metric='rel'):
            if a['A'] not in ARMS or a['method_A'] not in ('zero','switched'):continue
            q.append([a['A']+' '+how[a['method_A']],a['B']+' '+how[a['method_B']],f(a['paired_median']),f(a['lo']),f(a['hi']),
                '/'.join(a[k] for k in ('wins','ties','losses')),'/'.join(a['all_'+k] for k in ('wins','ties','losses'))])
        tab(['A','B','配对差','2.5%','97.5%','胜/平/负','全部配对'],q)
    s.append('## 初值对照')
    q=[]
    for n in LAYOUTS:
        for a in subset('summary',condition='nominal',layout=n):
            if a['strategy']=='switched':continue
            q.append([n,how[a['strategy']],interval(a,'rel')]+[f(a[k]) for k in ('IoU','H','O','rms','total_sec','total_calls')]+[a['dual_wave']+'/10'])
    tab(['布局','方法','相对 L² [95%]','IoU','H','O','原波 RMS','秒','评价次数','双波'],q)
    s.append('## 全码上限与固定方案')
    s.append('每项列 S1 上限、S2 总秩和奇秩，最后一列为仅对 S2 降功率后的总秩。未突破上限的行不能推出 S1 已能达到该值。')
    q=[]
    for lv in levels:
        for a in subset('comparison',schedule='plan',solver=lv):
            b=one('power_lower',solver=lv,background=a['background'],assembly=a['assembly'])
            q.append([pretty[lv],a['background'],a['assembly'],a['used'],f(a['bound']),a['S1_cap'],a['S2_rank'],a['odd'],b['rank']])
    tab(['层','背景','条件','上界来源','实数上界','整数上限','总秩','奇秩','降功率'],q)
    s.append('## 原始波与谱的相对差')
    s.append('以母稿 14×2 积分解为分母，四频拼接后取范数。S1 奇方向理论为零，以横线表示相对差无定义。差分波在两个背景行共用同一对球和空场。')
    q=[]
    for lv in levels[1:]:
        for n in ('S1','S2'):
            for a in subset('discrepancies',layout=n,solver=lv,reference='RWG',schedule='plan',GHz='all'):
                q.append([pretty[lv],n,a['background']]+[f(a[k]) if a[k] else '—' for k in ('S12','S4','differential','jacobian','spectrum','odd_relative')])
    tab(['层','布局','背景','十二口','主动波','差分波','雅可比','全谱','奇谱'],q)
    s.append('更多小数位和每频细目见[逐频差异](data/discrepancies.csv)、[全部奇异值](data/singular_values.csv)、[同档金属对照](data/matched.csv)和[所有上限](data/all_bounds.csv)。')
    (HOME/'TABLES_ZH.md').write_text('\n\n'.join(s)+'\n')
if __name__=='__main__':make()
