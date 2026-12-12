"""Regenerate the manuscript tables from sealed C scores."""
import csv
from pathlib import Path

EV=Path(__file__).resolve().parent/"evidence"
NAMES={"dbim":"DBIM–LM","root":"Root"}


def load(name):
    with (EV/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def render(rows,title,cols):
    out=[f"## {title}","","| 实物 | 方法 | "+" | ".join(x[0] for x in cols)+" |",
         "|:---|:---|"+"---:|"*len(cols)]
    for r in rows:
        cells=[r["target"],NAMES[r["method"]]]
        for _,key,fmt in cols:
            if fmt=="raw":
                cells.append(r.get(key,""))
            else:
                cells.append(format(float(r[key]),fmt))
        out.append("| "+" | ".join(cells)+" |")
    return "\n".join(out)+"\n"


def main():
    main,ang=load("main"),load("angles")
    path=load("trajectory")
    maximum=min([int(r["selected_step"]) for r in main])
    common=[]
    if maximum>=0:
        common=[row for row in path if row["protocol"]=="main" and int(row["step"])==maximum
                and row["paid"]=="True"]
    tables=["# 实测三维逐臂结果\n"]
    tables.append(render(main,"主合同名义材料",
        [("全图 Rel-L2","contrast_rel_l2",".3%"),("内部相对误差","interior_rel_l2",".3%"),
         ("内部 RMSE","inside_epsilon_rmse",".4f"),("背景 RMS","outside_epsilon_rms_over_air",".5f"),
         ("IoU","iou",".4f"),("网格上限","iou_ceiling",".4f"),("峰值 χ","peak_chi",".4f")]))
    tables.append(render(main,"主合同复波相对误差",
        [("训练 PP","fit_rel_l2",".3%"),("同频 TP","cross_only_24",".3%"),
         ("5.25 PP","in_pp_24",".3%"),("5.25 TP","in_tp_24",".3%"),
         ("带外 PP","out_pp_24",".3%"),("带外 TP","out_tp_24",".3%"),
         ("带外 TP 48³","out_tp_48",".3%"),("粗细波差","fine_coarse_over_observed",".3%")]))
    tables.append(render(main,"主合同正交分量除以各自参考能量",
        [("强","strong_abs",".6f"),("弱","weak_abs",".6f"),("未分辨","unres_abs",".6f"),
         ("块外","outside_block_abs",".6f"),("弱占材料误差","weak_share",".2%"),
         ("接收主块","rx_strong_abs",".6f"),("接收弱块","rx_weak_abs",".6f")]))
    tables.append(render(ang,"4 GHz 独立角度留出",
        [("训练 PP","fit_rel_l2",".3%"),("未见接收","receiver",".3%"),("未见发射","source",".3%"),
         ("同时留出","both",".3%"),("全图 Rel-L2","contrast_rel_l2",".3%"),
         ("弱量","weak_abs",".6f"),("IoU","iou",".4f"),("拟合 s","fit_s",".2f")]))
    tables.append(render(main,"主合同实测时钟",
        [("共享 s","shared_s",".2f"),("门计算 s","metric_s",".2f"),
         ("最后接纳步","selected_step","raw"),("接纳时刻 s","selected_s",".2f"),
         ("拟合 s","fit_s",".2f"),("24³ 读出 s","read24_s",".2f"),
         ("48³ 读出 s","read48_s",".2f"),("总计 s","total_s",".2f"),("拟合卷积列","fit_mvp","raw")]))
    if common:
        tables.append(render(common,f"统一到各臂均完成的第 {maximum} 步",
            [("接纳时刻 s","time_s",".2f"),("训练 PP","train",".3%"),
             ("全图 Rel-L2","contrast_rel_l2",".3%"),("弱量","weak_abs",".6f"),
             ("内部 RMSE","inside_epsilon_rmse",".4f"),("背景 RMS","outside_epsilon_rms_over_air",".5f"),
             ("IoU","iou",".4f")]))
    all_limits=load("gate_path")
    for p,label in [("main","主合同"),("angles","4 GHz 专项")]:
        rows=[r for r in all_limits if r["protocol"]==p and r["selected"]=="True"]
        tables.append(render(rows,label+"材料的惩罚变化上限",
            [("数据项","data",".6g"),("原二次项","prior",".6g"),("根号项","root",".6g"),
             ("相对原罚降低","relative",".6%"),("低频无限增益上限","infinite_information_cap",".6%"),
             ("减少量 / 数据项","change_over_data",".3e")]))
    (EV/"tables.md").write_text("\n".join(tables))


if __name__=="__main__":
    main()
