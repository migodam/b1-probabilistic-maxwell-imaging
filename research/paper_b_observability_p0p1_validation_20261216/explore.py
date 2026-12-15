"""Offline, self-contained view of every scored 48-evaluation endpoint."""
from study import *
from evaluate import locked
import base64
def pack(x):
    z=np.asarray(x)
    if np.iscomplexobj(z):z=z.astype('<c8').view('<f4')
    return base64.b64encode(z.astype('<f4').tobytes()).decode()
def run():
    locked()
    truth=np.load(WORK/'truth/inputs.npz')['x']
    q=np.load(WORK/'held/reference.npz')
    meta=[dict(x=pack(x),p=pack(q['projection'][j]),h=pack(q['H'][j]),o=pack(q['O'][j])) for j,x in enumerate(truth)]
    data={}
    for r in cb.csvread(DATA/'results.csv'):
        name=r['path']
        with np.load(WORK/name) as m,np.load(WORK/'held'/name) as w:
            data['|'.join(r[k] for k in ('layout','strategy','target','assembly'))]=dict(
                x=pack(m['x']),h=pack(w['H']),o=pack(w['O']),
                **{k:float(r[k]) for k in ('rel','IoU','floor','H','O','rms','total_sec','trigger')})
    assert len(data)==1760
    page=(HOME/'browser.template').read_text().replace('@@META@@',json.dumps(meta,separators=(',',':'))).replace('@@DATA@@',json.dumps(data,separators=(',',':')))
    (Path(sys.argv[1]) if len(sys.argv)>1 else HOME/'explore.html').write_text(page)
if __name__=='__main__':run()
