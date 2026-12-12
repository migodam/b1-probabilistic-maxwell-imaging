"""Write the formal contract from the fixed independent comparison and no test data."""
from choose import *
from datetime import datetime,timedelta,timezone
decide()
lock=json.loads((HERE/'LOCK.json').read_text())
time=datetime.fromtimestamp(lock['created_utc_s'],tz=timezone(timedelta(hours=8)))
arms=lock['arms'];policy=lock['policy']
def method(k):
    return dict(C0='直接均值',P='前轮切线过滤 INR',N='本轮去白化 INR',
                D='三线性',Z='零引导',B='本轮 INR',F='原直接 INR')[k]
text=f"""# 12 件闭腔正式实验冻结

新加坡时间 {time:%Y-%m-%d %H:%M:%S}。本文件与 [LOCK.json](LOCK.json) 源自在先写定的[研究主张](CLAIM_ZH.md)和[选择顺序](PLAN_ZH.md)。[八件独立开发](development.csv)中按允许条件和预定排序选择 {lock['selected']}，见[完整排序指标](selection.csv)。冻结前未加载旧组正式测量，未生成新组六件，未取用原对象的分数、标签和留出波选参数。此后两组均须按同一程序执行。

|臂|引导|λ|a 或 θ|白化|
|---|---|---:|---:|---|
"""
for k in arms:
    _,p,a,w=policy[k]
    text+=f"|{k}|{method(k)}|{p:g}|{a:g}|{'是' if w else '否'}|\n"
if 'F' not in arms:text+='\n本次 N 与原直接 F 完全相同，只执行 N。\n'
text+=f"""
P 的 .25 是前次切线过滤保留系数 θ，其余引导列为 a。C0 为固定对照，每件每臂重新从常数 .12 做两网格均值，每格上限 6 步。固定均值细化至多三步，真实名义原波与本臂带正则目标必须严格双下降。每一件、每臂以同一台独立单线程 CPU 全额计 210 秒，包括冷装配、名义码、失败试探、逐件网络、全部原波及留出读出。180 秒后不再受理新候选。允许程序正常早停。超时、未动、任何 KKT 或盒约束越界必须保留。更完整的数值合同沿用上述事前计划。

[观测登记](observations.csv)共 36 条。原组六件为已曝光复演。确认组六件的种子及随机流顺序见事前计划，模板按 0、1、2、3、0、1 使用。新组先生成独立合法输入和封存参照。两组均仅向反演进程交付各自合法输入。共 {len(arms)*12} 个独立计费端点，臂序按锁定单循环移位，裸阵按每件反序。所有核验使用同一端点本身的 12³ 材料。先封存全体材料及试探，再封存全部 H1/H2 裸阵，仅此后允许提取名义 H2 码。全体留出预测封存后才对任一对象读取评分参考或历史数组。

主检验为 B 对 C0，H1 和 H2 实际带噪复波分别严格下降，12³ 与 6³ 材料 Rel-L2 不增且 IoU 不降。实际细格差二范数大于 1e−10 且双方均满足预算。原组与新组各自检验 6/6。还须报告 B 对 N、P、D、Z 以及其他已列对照，所有原始绝对误差和分割原图保留。禁止重新选择方法覆盖结果。
"""
path=HERE/'FREEZE_ZH.md'
if path.exists():assert path.read_text()==text
else:path.write_text(text)
