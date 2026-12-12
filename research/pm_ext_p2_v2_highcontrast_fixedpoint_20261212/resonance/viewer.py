"""Generate a small standalone slice comparator. Metrics always use original floats."""
from tables import *
import base64,zlib
import json
def encode(a):
    raw=np.rint(np.clip(a.ravel(),0.,12.)*(255/12)).astype(np.uint8)
    n=round(raw.size**(1/3))
    assert n**3==raw.size
    return [n,base64.b64encode(zlib.compress(raw,1)).decode('ascii')]
def main():
    archive={}
    for cohort,batch in [('fresh','blind'),('fixed','known'),('challenge','confirm')]:
        if not (E/(batch+'.csv')).exists():continue
        rows=grade.read_csv(E/(batch+'.csv'))
        for name in sorted(set(r['target'] for r in rows)):
            lab=dict(fresh='新形状',fixed='已知几何',challenge='复验')[cohort]+' '+name
            r0=only(rows,target=name)[0]
            lab+='　'+dict(gap='双球',shell='偏心核壳',hollow='空心体')[r0['family']]+'　ε′ᵣ = '+r0['eps']
            root=ROOT/cohort
            m={}
            with np.load(root/'offline'/(name+'.npz')) as a:
                for n in ['32','24']:m[n]=encode(a['xs'+n])
            m['arms']={}
            for method in ORDER:
                actual='BareLM' if cohort=='challenge' and method=='SweepPort' else method
                t=only(rows,target=name,method=actual)
                with np.load(ROOT/batch/'fits'/(name+'_'+actual+'.npz')) as z:
                    frame=encode(z['x'])
                scores={r['reference']:[float(r[k]) for k in ('fine_rel','fine_iou','H1','H2','fine_inside',
                              'fine_background','fine_vol','wall','pass_fine','H1n','H2n')] for r in t}
                m['arms'][actual]=dict(data=frame,metrics=scores,shape=t[0]['model'])
            archive[lab]=m
    s=(HERE/'viewer.in').read_text()
    (HERE/'viewer.html').write_text(s.replace('==ARCHIVE==',json.dumps(archive,ensure_ascii=False,separators=(',',':'))))
if __name__=='__main__':main()
