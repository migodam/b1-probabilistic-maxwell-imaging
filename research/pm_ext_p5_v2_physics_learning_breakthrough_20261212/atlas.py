"""Build a synchronized offline slice and complex-wave reader from scored materials."""
from offline import *
import base64,importlib.util
def encode(v,threshold=.30):
    assert v.shape in ((12,)*3,(24,)*3) and v.min()>=0 and v.max()<8
    buf=(np.rint(4096*v).astype('<u2')|((v>=threshold).astype('<u2')<<15)).tobytes()
    return base64.b64encode(buf).decode('ascii')
def build():
    check()
    spec=importlib.util.spec_from_file_location('fresnel_colors',U/'fresnel/figures.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    store={};blank={};sigma={}
    def trace(name,snr,a,b):
        sig=sigma[name,snr]
        z=np.vstack(((a-blank[name][0])[:,:,0,0]/sig[0],(b-blank[name][1])[:,0,1]/sig[1]))
        assert z.shape==(5,24)
        return np.stack((z.real,z.imag),axis=1).round(6).tolist()
    for n in TARGETS:
        with np.load(SRC/'vault'/f'{n}.npz') as z:
            store[n]=dict(truth=encode(z['x_fine']),waves={})
            blank[n]=[z[g+'_blank'] for g in ('h1','h2')]
            for s in (70,80):
                sigma[n,s]=[np.sqrt(2)*float(z[f'{g}_sigma_{s}']) for g in ('h1','h2')]
                store[n]['waves'][str(s)]=trace(n,s,z[f'h1_{s}'],z[f'h2_{s}'])
    for r in getcsv(E/'scores.csv'):
        n=r['target'];s=int(r['snr']);a=r['arm'];stage=r['stage']
        if a=='Fisher' or (a=='PM' and stage!='full'):continue
        key=f'{s}_{a}_{stage}'
        if a=='PM':
            with np.load(SRC/'predictions'/f'{n}_{s}_pm_one_stage.npz') as p:
                x,h1,h2=(p[k][1] for k in ('x','h1','h2'))
        else:
            with np.load(J/'panel'/f'{n}_{s}_{a}.npz') as p:
                x,h1,h2=(p[stage+'_'+k] for k in ('material','h1','h2'))
        store[n][key]=[encode(x),*[float(r[k]) for k in ('rel_l2','iou_30','h1_sigma','h2_sigma','native_iou','charged_s')]]
        store[n]['waves'][key]=trace(n,s,h1,h2)
    f=U/'fresnel'
    with np.load(f/'maps.npz') as maps:
        for r in getcsv(f/'summary.csv'):
            if r['selection']!='primary':continue
            n=r['target'];arm=r['arm']
            d=store.setdefault(n,dict(truth=encode(maps[n+'_gt'],.5),xyz=maps[n+'_idx'].tolist()))
            d['B' if arm=='B' else 'DBIM']=[encode(maps[n+'_'+arm],.5),*[float(r[k]) for k in ('contrast_rel_l2','iou','out_tp')]]
    lut=(mod.CMAP(np.linspace(0,1,256))[:,:3]*255).round().astype(int).tolist()
    out=(U/'atlas.template.html').read_text().replace('__LUT__',json.dumps(lut)).replace('__DATA__',json.dumps(store,separators=(',',':')))
    (U/'atlas.html').write_text(out)
if __name__=='__main__':build()
