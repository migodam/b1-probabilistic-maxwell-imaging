"""One local, self-contained quantitative viewer. Only encoded display values are rounded."""
from study import *
from assess import verify_all,result
from pec_check import cases,path,truth
from io_utils import read
import base64,json
from plotstyle import matplotlib
def encode(x):
    assert np.isfinite(x).all() and x.max()<=5.5+1e-8 and x.min()>=-1e-9
    return base64.b64encode(np.round(np.clip(x.ravel()/5.5,0,1)*65535).astype('<u2').tobytes()).decode()
def main():
    verify_all()
    out={p:dict(n=24 if p in ('classic','sparse') else 12,truth={},items=[]) for p in ('sparse','classic','pec','expanded','ensemble')}
    def add(r,panel,x,t,kind=''):
        row=out[panel];n=r['target']
        if n not in row['truth']:row['truth'][n]=encode(t)
        assert x.size==(row['n']//2)**3 and t.size==row['n']**3
        row['items'].append(dict(target=n,snr=int(r['snr']),k=int(r['k']),t=int(r['budget_s']),arm=kind or r['arm'],
            values=encode(x),metrics=[float(r[f]) for f in ('rel_l2','iou_30','h1_noisy_contrast_relative',
                       'h2_noisy_contrast_relative','volume_ratio_30','fpr')],ok=bool(r['converged'])))
    for r in read(EV/'scores.csv'):
        n=r['target'];p=r['panel']
        with np.load(source(n)/'vault'/(n+'.npz')) as v:
            a=n,int(r['snr']),int(r['k']),r['arm']
            add(r,p,result(a)['x'],v['x_fine'])
    for p,r in cases():
        t=truth(r['target'])['fine_x']
        x=load(path(p,r))['x']
        if p=='fast544':add(r,'expanded',x,t,'fast544')
        else:add(r,p,x,t)
        if p=='pec' and r['k']==24 and r['arm'] in ('empty','serial','async'):add(r,'ensemble',x,t)
    colors=np.round(255*matplotlib.colormaps['magma'](np.linspace(0,1,256))[:,:3]).astype(int).tolist()
    data=json.dumps(out,separators=(',',':'),allow_nan=False)
    page=(U/'viewer_template.txt').read_text().replace('__INPUT__',data).replace('__COLORS__',json.dumps(colors))
    (U/'viewer.html').write_text(page)
    print({k:len(v['items']) for k,v in out.items()})
if __name__=='__main__':main()
