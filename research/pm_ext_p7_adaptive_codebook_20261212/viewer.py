"""Self-contained native-voxel slices and volume renderer for all sealed estimates."""
from settings import HERE, EV, RUN, SOURCE, np, TARGETS
from compare import panels,H1,H2
from io_utils import read
import base64,json
import matplotlib
def encode(x):
    x=np.asarray(x).ravel()
    return base64.b64encode(np.round(np.clip(x/5.5,0,1)*65535).astype('<u2').tobytes()).decode()
def main():
    out={}
    for panel,rows in [*panels(),('extended',read(HERE/'cavity/extended.csv'))]:
        truth={}
        items=[]
        if panel in ('cavity','extended'):
            with np.load(RUN/'cavity/scoring.npz') as z:
                for r in rows:
                    truth[r['target']]=encode(z['truth_fine'][int(r['observation_index'])])
        else:
            for n in TARGETS:
                with np.load(SOURCE/'vault'/(n+'.npz')) as z:truth[n]=encode(z['x_fine'])
        for r in rows:
            if panel in ('cavity','extended'):
                file=RUN/'cavity'/('predictions' if panel=='cavity' else 'extended')/(r['observation_id']+'.npz')
            else:
                file=RUN/('long' if panel=='long' else 'pred')/(r['key']+'.npz')
            with np.load(file) as z:
                items.append(dict(target=r['target'],snr=r['snr'],k=r['k'],t=r['budget_s'],arm=r['arm'],
                    values=encode(z['x']),metrics=[r[v] for v in ('rel_l2','iou_30',H1,H2,'volume_ratio_30')],
                    ok=bool(r['acquisition_ok'] and not r['fit_late'])))
        out[panel]=dict(truth=truth,items=items,n=12 if panel in ('cavity','extended') else 24)
    colors=np.round(255*matplotlib.colormaps['magma'](np.linspace(0,1,256))[:,:3]).astype(int).tolist()
    data=json.dumps(out,separators=(',',':'),allow_nan=False)
    page=(HERE/'viewer_template.txt').read_text().replace('__INPUT__',data).replace('__COLORS__',json.dumps(colors))
    (HERE/'viewer.html').write_text(page)
if __name__=='__main__':main()
