"""Human-readable paired tables from the archived rows, with original clocks kept separate."""
from grade import verify,Z
from prefix import *
from offline import getcsv
from readers import names
def fmt(v,n=3):
    if v in ('',None) or not np.isfinite(float(v)):return '—'
    return f'{float(v):.{n}f}'
def show():
    _,plan=verify();end=plan['primary']
    reports=getcsv(Z/'scores.csv')
    past=getcsv(E/'scores.csv')
    final={(r['target'],r['snr'],r['arm']):r for r in reports if r['stage']==end}
    for r in past:
        if (r['arm'],r['stage']) not in (('PM','full'),('Fisher','full'),('A','fine')):continue
        final[r['target'],r['snr'],'V2' if r['arm']=='A' else r['arm']]=r
    lines=[]
    def p(s=''):lines.append(s)
    def table(cols):
        p('|'+cols+'|')
        p('|---|'+'---:|'*cols.count('|'))
    def row(*a):p('|'+'|'.join(map(str,a))+'|')
    def vals(r,ks,n=3):return [fmt(r.get(k),n) for k in ks.split()]
    p('# 两组材料、两档噪声和各对照的逐件记录')
    p()
    p('每组 6 件，双档配对。V2 是前一版 A，PM 与 Fisher 取母组长预算端点。C 是共同步数的纯物理，P 用学习初值与近端但保留原斜率，L 从 A 中去掉子格学习残差，A 用完整新网络。CAL 与 RAW 是 A 的去嵌与裸接。H1 和 H2 均为留出的带噪复波，以 σ 为单位。')
    p()
    p('粗误差和内部误差按 12³ 体平均。内部仅算完全处于真值介质的块，背景 RMS 只算完全处于空气的块。完全内部为空时留空。主 IoU 为重复粗格，细误差、原生 IoU 与体积比按显示材料评分。四项为主误差、主 IoU、H1 和 H2 一起过线。新件未运行母组历史算法。')
    p()
    p('[报告](REPORT_ZH.md) · [交互切面](atlas.html) · [全部保存端点](evidence/scores.csv) · [逐件配对差](evidence/paired.csv) · [共用起点](evidence/common_start.csv)')
    p()
    for g,lab in [('old','旧六件的冻结重放'),('new','新六件的独立确认')]:
        for db in ('70','80'):
            p('## '+lab+'，'+db+' dB')
            p()
            for n,title in names.items():
                if (g=='old')==n.startswith('conf'):continue
                p(f'### {title} · {db} dB')
                p()
                table('算法|粗误差|主 IoU|细误差|原生 IoU|体积比|内部误差|背景 RMS|拟合 σ|H1|H2|秒|四项')
                arms=(['PM','Fisher','V2'] if g=='old' else [])+plan['arms'][g]
                for a in arms:
                    r=final[n,db,a]
                    row(a,*vals(r,'rel_l2 iou_30 native_l2 native_iou native_volume target_interior_rel_l2 background_rms'),
                        *vals(r,'fit_sigma h1_sigma h2_sigma charged_s',2),'通过' if r['joint4']=='1' else '未过')
                p()
                ref=final[n,db,'A']
                if ref.get('core_mean'):
                    table('算法|核内真值|核内估计|均值绝对误差|核 IoU|重复格核均值|重复格核 IoU')
                    for a in arms:
                        row(a,*vals(final[n,db,a],'core_truth core_mean core_error core_iou projected_core_mean projected_core_iou'))
                    p()
                if ref.get('void_fill'):
                    table('算法|区域均值|预测占据率|真值占据率|重复格占据率')
                    for a in arms:
                        r=final[n,db,a]
                        row(a,*vals(r,'void_mean void_fill'),fmt(0 if g=='new' else r['void_truth']),fmt(r['projected_void_fill']))
                    p()
                if g=='new':
                    table('算法|特征体素数|特征平均绝对误差|特征召回|重复格特征误差|重复格召回')
                    for a in arms:
                        r=final[n,db,a]
                        row(a,r['feature_n'],*vals(r,'feature_mae feature_recall projected_feature_mae projected_feature_recall'))
                    p()
    p('## 各计时边界与失败归属')
    p()
    p('以下仅列 A。主时钟含输入、网络加载、校准、求解和最终留出预测。总进程还包括解释器、导入、输出以及诊断读出。旧组末两列对应旧 PM 逐件时间倍数与完整严格判定。完整严格判定还要求不弱于母组的四项和适用结构。')
    p()
    table('对象|dB|粗网 s|细网 s|读出 s|主时钟 s|进程 s|PM 倍数|严格')
    for n,title in names.items():
        for db in ('70','80'):
            r=final[n,db,'A']
            row(title,db,*vals(r,'coarse_s fine_s forecast_s charged_s dispatch_s speed_ratio',2),
                {'0':'未过','1':'通过','':'—'}[r.get('strict','')])
    p()
    p('## 超出训练范围的五件压力材料')
    p()
    table('类别|序号|真峰值|估计峰值|粗误差|主 IoU|原生 IoU|拟合 σ|H1|H2|秒|报警')
    for r in getcsv(Z/'pressure.csv'):
        if r['stage']==end:
            row(r['family'],r['idx'],*vals(r,'peak_gt peak_x l2 coarse_iou iou'),*vals(r,'fit_sigma h1 h2 charged_s',2),
                '是' if r['alert']=='1' else '否')
    p()
    p('旧组渐变壳的几何空区含部分体积，因此应以真值占据率为参照。新组只有 conf01 是封闭内腔，其余三个空气检验区为轴向通道、楔缝和曲面通道。[结构定义](../confirmation/PROTOCOL_ZH.md) · [逐次试探和拒绝](evidence/trajectory.csv) · [压力原表](evidence/pressure.csv)')
    (here/'TABLES_ZH.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':show()
