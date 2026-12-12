"""Repeat counts never enter the score as additional specimens."""
from prefix import *
from offline import getcsv
Z=here/'evidence'
def main():
    rows=getcsv(Z/'validation.csv')
    out=[]
    for r in rows:
        if r['backend'] not in ('mps','cpu') or int(r['snr'])!=80:continue
        q=[t for t in rows if t['backend']=='cuda' and all(t[k]==r[k] for k in ('idx','run','end'))]
        assert len(q)==1
        t=q[0]
        d={k:r[k] for k in ('run','idx','end','family','backend','snr')}
        for k in ('l2','fine','coarse','iou','h1','h2','fit','accepted'):
            d[k+'_abs']=abs(float(r[k])-float(t[k]))
        out.append(d)
    assert len(out)==27
    write_csv(Z/'dev_hardware.csv',out)
    for device in ('cpu','mps'):
        final=[r for r in out if r['backend']==device and int(r['end'])==5]
        print(device,len(final),{k:max(r[k] for r in final) for k in list(out[0]) if k.endswith('_abs')})
if __name__=='__main__':main()
