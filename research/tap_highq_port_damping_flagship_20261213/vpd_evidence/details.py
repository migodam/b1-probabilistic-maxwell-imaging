"""Fill the reproducible report tables using only the scored arrays/tables."""
from plots import *
names={'VPD':'VPD 12','Reverse':'逆序续频','Multi':'三起点 LM','Frozen':'冻结 12','Adaptive':'自适应频序',
       'Probe':'数据选增量','DBIM':'DBIM–LM','Hop':'升序续频','Small':'VPD 1.5','CIE':'CIE-I','SDBIM':'腔体 S-DBIM–LM',
       'CIE_Reset':'同重启 CIE-I','VPD_CIE':'VPD+CIE-I','Reset':'仅重置 LM'}
def table(rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
def row(r):
    return [names[r['method']],r['joint'],r['waves']]+['%.4f'%float(r[k]) for k in ['fine_rel','fine_iou','H1','H2','fine_inside','fine_background']]+['%.2f'%float(r['time'])]
def primary():
    data=rd(E/'primary_summary.csv')
    return '|方法|联合|双波|材料|IoU|H1|H2|内部|背景|合计秒|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'+table([row(sel(data,method=m)[0]) for m in ['DBIM','Reset','Multi','Reverse','Adaptive','Frozen','SDBIM','CIE','CIE_Reset','VPD_CIE','Small','VPD','Probe']])
def phase_table():
    data=rd(E/'phase_q.csv')
    order=['DBIM','Hop','Reverse','Adaptive','Frozen','CIE','VPD','Probe']
    def totals(metric,q=None):
        return [sum(int(r[metric]) for r in sel(data,method=m) if q is None or int(r['q'])==q) for m in order]
    return table([[q,*totals('joint',q)] for q in [30,100,300,1000]]+
                 [['联合合计',*totals('joint')],['仅看双波',*totals('waves')]])
def band_table():
    d=rd(E/'bands_summary.csv')
    return '|频带|方法|联合|双波|材料|IoU|H1|H2|内部|背景|合计秒|\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'+table([[band,*row(sel(d,method=m,band=i)[0])] for i,band in enumerate(['I','II','III'],1) for m in ['DBIM','Hop','Reverse','Adaptive','Frozen','Multi','VPD','Probe']])
def hardware():
    d=rd(E/'coverage.csv')
    lines=[]
    for layout,title in [('F4','固定四口'),('A10','10 隙'),('A12','12 隙'),('A20','20 隙各自变换'),('Join','20 隙先拼接')]:
        r=sel(d,layout=layout,method='VPD')[0];s=sel(d,layout=layout,method='Split')[0]
        lines.append([title,r['joint'],r['waves'],*[f"{float(r[k]):.4f}" for k in ['fine_rel','H1','H2']],s['joint'],s['waves']])
    return table(lines)
def run():
    p=Z/'REPORT_ZH.md'
    txt=(Z/'article.in').read_text()
    for key,fun in [('primary',primary),('phase',phase_table),('band_table',band_table),('coverage',hardware)]:
        marker='<!--'+key+'-->'
        if marker in txt:txt=txt.replace(marker,fun())
    assert '<!--' not in txt
    p.write_text(txt)
if __name__=='__main__':run()
