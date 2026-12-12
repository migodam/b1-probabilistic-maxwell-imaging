"""Offline rank-and-slice browser for the archived arrays."""
from plots import *
data={}
for arm,title,key in [('closed','原闭腔','closed_main'),('open','原布局去壁','open_main'),('mixed','内移错高','mixed_main'),
                       ('tight','内移错高去壁','tight_main'),('cal','标定球配平','cal')]:
    v=np.load(OUT/('modes_'+arm+'.npz'))['sv']
    pred=np.load(OUT/(key+'_pred.npz'))['x'].reshape(6,-1)
    data[arm]=dict(title=title,v=v.tolist(),x=pred.round(6).tolist(),color=COL[arm])
a=np.load(OUT/'parents.npz')
payload=dict(data=data,ref=a['fine'].reshape(6,-1).round(6).tolist(),
             colors=['#'+'%02x%02x%02x'%tuple(map(int,c[:3])) for c in (255*plt.get_cmap('viridis')(np.arange(256)/255)).round()])
(ROOT/'explore.html').write_text((ROOT/'explore.template').read_text().replace('P6DATA',json.dumps(payload,ensure_ascii=False,separators=(',',':'))))
