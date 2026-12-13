import design as d, hardware as h, fine,model,sys,json
from pathlib import Path
from screen import hull,np
def cal(name,f):
    a=np.load(d.DATA/'calibration'/f'{name}_main_{round(f*1000)}.npz')
    return a['z'],a['zb']
def pool(name,f):
    z,zb=cal(name,f)
    return [h.powers(*cal('S1',f),f,h.CODES),h.powers(z,zb,f,h.CODES),h.powers(z,zb,f,h.CODES,0 if f==3 else np.arange(len(h.CODES))%16,h.GAIN)]
def go():
    fine.prep('S1',d.array_geo())
    orders=json.loads((d.DATA/'order.json').read_text())
    gs=json.loads((d.DATA/'auxiliary.json').read_text())
    rows=[]
    for name in orders:
        g=gs[name]
        fine.prep(name,g)
        pts={};valid=True
        for f in h.FS:
            ctr,r=hull(pool(name,f))
            valid &= r>.01
            pts[str(f)]=dict(point=ctr,margin=r)
            rows.append(dict(name=name,f=f,p1=ctr[0],p2=ctr[1],margin=r))
        d.table(d.DATA/'hull.csv',rows)
        if not valid:continue
        d.dump(d.DATA/'geometry.json',dict(S1=d.array_geo(),S2=g,S3=g))
        d.dump(d.DATA/'frozen_layout.json',dict(chosen=name,targets=pts))
        print('CHOSEN',name,flush=True)
        for f in h.FS:
            source=model.path(name,f)
            if source.exists():
                model.path('S2',f).unlink(missing_ok=True)
                d.os.link(source,model.path('S2',f))
            else:model.model('S2',f)
        model.model('S2',3.6)
        return
    raise RuntimeError('no calibration intersection')
if __name__=='__main__':go()
