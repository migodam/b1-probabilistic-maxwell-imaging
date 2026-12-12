"""Interactive cost versus material error versus blind-wave residual. Pure HTML and canvas."""
from offline import *
def main():
    check()
    src=getcsv(E/'scores.csv')
    points=[]
    for sn in [70,80]:
        for name in ['all',*TARGETS]:
            rows=[r for r in src if int(r['snr'])==sn and (name=='all' or r['target']==name)]
            for arm,st in sorted({(r['arm'],r['stage']) for r in rows}):
                q=[r for r in rows if r['arm']==arm and r['stage']==st]
                def med(key):return round(float(np.median([float(r[key]) for r in q])),6)
                info={k:med(k) for k in ['charged_s','rel_l2','iou_30','native_iou','h1_sigma','h2_sigma']}
                points.append(dict(s=sn,n=name,a=arm,t=st,count=sum(int(r['joint4']) for r in q),**info))
    doc=(U/'frontier.template.html').read_text().replace('__POINTS__',json.dumps(points,separators=(',',':')))
    (U/'frontier.html').write_text(doc)
if __name__=='__main__':main()
