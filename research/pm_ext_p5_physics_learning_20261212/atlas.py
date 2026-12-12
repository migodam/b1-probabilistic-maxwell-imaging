"""Small offline viewer. Only arrays from the completed evaluation are encoded."""
from figures import cm
from common import *
from infer import resultpath
from evaluate import validate
from contract import TARGETS
import csv,json,base64

def image(v,threshold=.30):
    assert v.shape in ((12,)*3,(24,)*3)
    return base64.b64encode((np.rint(4096*v).astype('<u2')|((v>=threshold).astype('<u2')<<15)).tobytes()).decode('ascii')

def build():
    validate()
    data={}
    blank={};sigma={}
    def trace(name,snr,a,b):
        coef=sigma[name,snr]
        w1=(a-blank[name][0])[:,:,0,0]/coef[0]
        w2=(b-blank[name][1])[:,0,1]/coef[1]
        z=np.vstack((w1,w2))
        assert z.shape==(5,24)
        return np.stack((z.real,z.imag),axis=1).round(6).tolist()
    for name in TARGETS:
        with np.load(SRC/'vault'/f'{name}.npz') as z:
            data[name]=dict(truth=image(z['x_fine']),waves={})
            blank[name]=[z[g+'_blank'] for g in ['h1','h2']]
            for snr in SNRS:
                sigma[name,snr]=[np.sqrt(2)*float(z[f'{g}_sigma_{snr}']) for g in ['h1','h2']]
                data[name]['waves'][str(snr)]=trace(name,snr,z[f'h1_{snr}'],z[f'h2_{snr}'])
    for r in csv.DictReader((EVIDENCE/'scores.csv').open()):
        snr=int(r['snr']); name=r['target']; arm=r['arm']
        with np.load(resultpath(name,snr,arm)) as p:
            key='_'.join([str(snr),arm,r['budget']])
            data[name][key]=[image(p[r['budget']+'_x']),*[float(r[k]) for k in ['rel_l2','iou_30','h1_sigma','h2_sigma']]]
            data[name]['waves'][key]=trace(name,snr,p[r['budget']+'_h1'],p[r['budget']+'_h2'])
    with np.load(HERE/'fresnel/maps.npz') as z:
        for r in csv.DictReader((HERE/'fresnel/summary.csv').open()):
            if r['selection']!='primary':continue
            name=r['target'];arm=r['arm']
            obj=data.setdefault(name,dict(truth=image(z[name+'_gt'],.50),xyz=z[name+'_idx'].tolist()))
            obj[arm]=[image(z[name+'_'+arm],.50),*[float(r[k]) for k in ['contrast_rel_l2','iou','out_tp']]]
    lut=(cm(np.linspace(0,1,256))[:,:3]*255).round().astype(int).tolist()
    page=(HERE/'atlas.template.html').read_text().replace('__DATA__',json.dumps(data,separators=(',',':'))).replace('__LUT__',json.dumps(lut))
    (HERE/'atlas.html').write_text(page)
if __name__=='__main__': build()
